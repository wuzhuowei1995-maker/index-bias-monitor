import os
import json
from datetime import datetime, timezone, timedelta
import baostock as bs
import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. A股与中概参数（底层指数算全历史分位，自动折算为ETF价格）
# ==========================================
CN_WATCHLIST = [
    {
        "etf_key": "510300", "name": "沪深300ETF",
        "idx_bs": "sh.000300", "idx_yf": "000300.SS", "idx_adj": "3", "start": "2005-04-08", "min_p": 750,
        "etf_bs": "sh.510300", "etf_yf": "510300.SS",
        "start_th": 10.0, "add_th": 15.0, "cooldown": 10, "step_drop": 0.0,
        "tp_trigger": 50.0, "tp_refs": [50, 80, 90], "dec": 3,
    },
    {
        "etf_key": "510500", "name": "中证500ETF",
        "idx_bs": "sh.000905", "idx_yf": "000905.SS", "idx_adj": "3", "start": "2005-01-01", "min_p": 750,
        "etf_bs": "sh.510500", "etf_yf": "510500.SS",
        "start_th": 10.0, "add_th": 15.0, "cooldown": 10, "step_drop": 0.0,
        "tp_trigger": 50.0, "tp_refs": [50, 80, 90], "dec": 3,
    },
    {
        "etf_key": "512100", "name": "中证1000ETF",
        "idx_bs": "sh.000852", "idx_yf": "000852.SS", "idx_adj": "3", "start": "2005-01-01", "min_p": 750,
        "etf_bs": "sh.512100", "etf_yf": "512100.SS",
        "start_th": 5.0, "add_th": 10.0, "cooldown": 10, "step_drop": 0.0,
        "tp_trigger": 50.0, "tp_refs": [50, 80, 90], "dec": 3,
    },
    {
        "etf_key": "159915", "name": "创业板ETF",
        "idx_bs": "sz.399006", "idx_yf": "399006.SZ", "idx_adj": "3", "start": "2010-06-01", "min_p": 750,
        "etf_bs": "sz.159915", "etf_yf": "159915.SZ",
        "start_th": 1.0, "add_th": 5.0, "cooldown": 10, "step_drop": 0.0,
        "tp_trigger": 50.0, "tp_refs": [50, 80, 90], "dec": 3,
    },
    {
        "etf_key": "513050", "name": "中概互联ETF",
        "idx_bs": "sh.513050", "idx_yf": "513050.SS", "idx_adj": "2", "start": "2017-01-01", "min_p": 500,
        "etf_bs": "sh.513050", "etf_yf": "513050.SS",
        "start_th": 5.0, "add_th": 5.0, "cooldown": 20, "step_drop": 8.0,
        "tp_trigger": 50.0, "tp_refs": [50, 80, 90], "dec": 3,
    },
]

# ==========================================
# 2. 美股宽基参数（直接基于 SPY / QQQ 全历史，耐心等 80/90 止盈）
# ==========================================
US_WATCHLIST = [
    {
        "etf_key": "SPY", "name": "标普500ETF (SPY)",
        "yf": "SPY", "start": "1993-01-01",
        "buy_th": 20.0, "buy_refs": [20, 10, 5], "step_drop": 5.0,
        "tp_trigger": 80.0, "tp_refs": [80, 90], "dec": 2,
    },
    {
        "etf_key": "QQQ", "name": "纳指100ETF (QQQ)",
        "yf": "QQQ", "start": "1999-01-01",
        "buy_th": 20.0, "buy_refs": [20, 15, 10], "step_drop": 6.0,
        "tp_trigger": 80.0, "tp_refs": [80, 90], "dec": 2,
    },
]

MA_WINDOW = 250


def fetch_series(bs_code, yf_code, start_date, adj_flag, bs_ok):
    rows = []
    if bs_ok and bs_code:
        try:
            rs = bs.query_history_k_data_plus(
                bs_code, "date,close",
                start_date=start_date, end_date="",
                frequency="d", adjustflag=adj_flag
            )
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except Exception:
            rows = []

    if len(rows) > 10:
        df = pd.DataFrame(rows, columns=["date", "close"])
    else:
        raw = yf.download(yf_code, start=start_date, auto_adjust=True, progress=False)
        if raw.empty:
            raise RuntimeError(f"无法获取 {bs_code or yf_code} 数据")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Close"]].dropna().reset_index()
        df.columns = ["date", "close"]

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def build_cn_payload(cfg, bs_ok):
    idx_df = fetch_series(cfg["idx_bs"], cfg["idx_yf"], cfg["start"], cfg["idx_adj"], bs_ok)
    idx_df["ma250"] = idx_df["close"].rolling(MA_WINDOW).mean()
    idx_df["bias"] = (idx_df["close"] - idx_df["ma250"]) / idx_df["ma250"] * 100
    idx_df = idx_df.dropna(subset=["bias"]).reset_index(drop=True)
    idx_df["bias_pct"] = idx_df["bias"].expanding(min_periods=cfg["min_p"]).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True
    )
    valid = idx_df.dropna(subset=["bias_pct"]).reset_index(drop=True)

    last_row = valid.iloc[-1]
    idx_px = float(last_row["close"])
    idx_ma = float(last_row["ma250"])

    if cfg["etf_bs"] == cfg["idx_bs"]:
        etf_px = idx_px
    else:
        recent_start = (last_row["date"] - timedelta(days=45)).strftime("%Y-%m-%d")
        etf_df = fetch_series(cfg["etf_bs"], cfg["etf_yf"], recent_start, "2", bs_ok)
        etf_px = float(etf_df["close"].iloc[-1])

    def to_etf_px(pct_level):
        target_bias = np.percentile(idx_df["bias"], pct_level)
        target_idx = idx_ma * (1.0 + target_bias / 100.0)
        return round(etf_px * (target_idx / idx_px), cfg["dec"])

    # 保留近 250 个交易日的 [日期, 分位]，供网页端实时校验“买入后是否站上暂停线”及冷却期
    recent = valid.tail(250)
    history = [
        [d.strftime("%Y-%m-%d"), round(float(p), 2)]
        for d, p in zip(recent["date"], recent["bias_pct"])
    ]

    return {
        "market": "CN",
        "key": cfg["etf_key"],
        "name": cfg["name"],
        "date": last_row["date"].strftime("%Y-%m-%d"),
        "close": round(etf_px, cfg["dec"]),
        "bias": round(float(last_row["bias"]), 2),
        "pct": round(float(last_row["bias_pct"]), 2),
        "dec": cfg["dec"],
        "start_th": cfg["start_th"],
        "add_th": cfg["add_th"],
        "cooldown": cfg["cooldown"],
        "step_drop": cfg["step_drop"],
        "tp_trigger": cfg["tp_trigger"],
        "px_start": to_etf_px(cfg["start_th"]),
        "px_add": to_etf_px(cfg["add_th"]),
        "tp_prices": [{"pct": t, "px": to_etf_px(t)} for t in cfg["tp_refs"]],
        "history": history,
    }


def build_us_payload(cfg):
    df = fetch_series(None, cfg["yf"], cfg["start"], None, False)
    df["ma250"] = df["close"].rolling(MA_WINDOW).mean()
    df["bias"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
    df = df.dropna(subset=["bias"]).reset_index(drop=True)

    last_row = df.iloc[-1]
    etf_px = float(last_row["close"])
    etf_ma = float(last_row["ma250"])
    last_bias = float(last_row["bias"])
    last_pct = float((df["bias"] <= last_bias).mean() * 100.0)

    def to_px(pct_level):
        return round(etf_ma * (1.0 + np.percentile(df["bias"], pct_level) / 100.0), cfg["dec"])

    return {
        "market": "US",
        "key": cfg["etf_key"],
        "name": cfg["name"],
        "date": last_row["date"].strftime("%Y-%m-%d"),
        "close": round(etf_px, cfg["dec"]),
        "bias": round(last_bias, 2),
        "pct": round(last_pct, 2),
        "dec": cfg["dec"],
        "buy_th": cfg["buy_th"],
        "step_drop": cfg["step_drop"],
        "tp_trigger": cfg["tp_trigger"],
        "buy_prices": [{"pct": t, "px": to_px(t)} for t in cfg["buy_refs"]],
        "tp_prices": [{"pct": t, "px": to_px(t)} for t in cfg["tp_refs"]],
    }


def render_html(cn_data, us_data, update_time):
    payload_json = json.dumps({"cn": cn_data, "us": us_data}, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>中美七大ETF收盘偏离分位监控</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8f9fa; color:#202124; margin:0; padding:16px; }}
  .wrap {{ max-width:1280px; margin:0 auto; background:#fff; border-radius:12px; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin:0 0 6px; font-size:21px; }}
  h2 {{ margin:24px 0 10px; font-size:15.5px; color:#3c4043; border-left:3px solid #1a73e8; padding-left:10px; }}
  .meta {{ color:#5f6368; font-size:13px; margin-bottom:14px; }}
  .banner {{ padding:13px 16px; border-radius:8px; font-size:14.5px; margin-bottom:16px; line-height:1.6; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; white-space:nowrap; }}
  th, td {{ padding:11px 9px; text-align:left; border-bottom:1px solid #eceff1; vertical-align:middle; }}
  th {{ background:#f8f9fa; color:#5f6368; font-weight:600; font-size:12.5px; }}
  .sub {{ font-size:12px; color:#80868b; margin-top:2px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12.5px; font-weight:600; }}
  .cost-box {{ display:flex; flex-direction:column; gap:4px; }}
  .inp-row {{ display:flex; align-items:center; gap:4px; }}
  input[type="number"] {{ width:78px; padding:4px 6px; border:1px solid #dadce0; border-radius:6px; font-size:13px; color:#202124; }}
  input[type="date"] {{ width:112px; padding:3px 5px; border:1px solid #dadce0; border-radius:6px; font-size:11.5px; color:#5f6368; }}
  input:focus {{ outline:none; border-color:#1a73e8; background:#f8fbff; }}
  .clear-btn {{ border:none; background:#f1f3f4; color:#5f6368; border-radius:4px; padding:3px 6px; font-size:11px; cursor:pointer; }}
  .clear-btn:hover {{ background:#e0e0e0; }}
  .foot {{ margin-top:18px; font-size:12px; color:#80868b; line-height:1.7; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>中美七大 ETF 收盘偏离分位监控</h1>
  <div class="meta">数据更新：{update_time}（北京时间） | 直接在下方输入实盘均价，自动保存在当前浏览器并实时重算（红涨绿跌）</div>
  <div id="banner" class="banner"></div>

  <h2>一、A股与中概 ETF（波段止盈：50%先跑一部分，80% / 90%继续）</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>ETF标的</th><th>操作状态</th><th>ETF收盘价</th><th>MA250偏离</th>
          <th>全历史分位</th><th>实盘均价 / 上次买入日</th><th>浮盈亏</th><th>加仓参考价(ETF)</th><th>分批止盈参考价(50%/80%/90%)</th>
        </tr>
      </thead>
      <tbody id="cn-tbody"></tbody>
    </table>
  </div>

  <h2>二、美股宽基 ETF（耐心持有：≤20%抄底，80% / 90%逐步止盈）</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>ETF标的</th><th>区间状态</th><th>ETF收盘价</th><th>MA250偏离</th>
          <th>全历史分位</th><th>实盘均价</th><th>浮盈亏</th><th>抄底/加仓参考价(ETF)</th><th>逐步止盈参考价(80%/90%)</th>
        </tr>
      </thead>
      <tbody id="us-tbody"></tbody>
    </table>
  </div>

  <div class="foot">
    使用说明：填入均价即视为持仓，清空均价即视为<b>空仓</b>。A股若填入「上次买入日」，系统会自动核对买入后是否站上暂停线重新武装及冷却期；所有止盈参考价均自动内置盈利保护（不低于你的实盘均价）。
  </div>
</div>

<script>
const DATA = {payload_json};
const STORAGE_KEY = "etf_bias_monitor_positions_v1";

function loadPositions() {{
  try {{ return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }}
  catch (e) {{ return {{}}; }}
}}

function savePosition(key, field, value) {{
  const pos = loadPositions();
  if (!pos[key]) pos[key] = {{ cost: "", date: "" }};
  pos[key][field] = value;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(pos));
  renderAll();
}}

function clearPosition(key) {{
  const pos = loadPositions();
  delete pos[key];
  localStorage.setItem(STORAGE_KEY, JSON.stringify(pos));
  renderAll();
}}

const BADGES = {{
  "可加仓":   ["background:#fce8e6;color:#c5221f;border:1px solid #f5c2c0;", "🔴 可加仓"],
  "可以抄底": ["background:#fce8e6;color:#c5221f;border:1px solid #f5c2c0;", "🔴 可以抄底"],
  "暂停不动": ["background:#f1f3f4;color:#5f6368;border:1px solid #dadce0;", "⏸️ 暂停不动"],
  "正常持有": ["background:#f1f3f4;color:#5f6368;border:1px solid #dadce0;", "⏸️ 正常持有"],
  "开始止盈": ["background:#e6f4ea;color:#137333;border:1px solid #b7dfbf;", "🟢 开始止盈"],
  "逐步止盈": ["background:#e6f4ea;color:#137333;border:1px solid #b7dfbf;", "🟢 逐步止盈"],
}};

function evalCN(item, saved) {{
  const cost = parseFloat(saved?.cost);
  const lastDate = saved?.date || "";
  const d = item.dec;
  const hasCost = !isNaN(cost) && cost > 0;

  let status, pnl = null, pnlStr = "-", buyRef, tpRef;

  if (!hasCost) {{
    status = item.pct <= item.start_th ? "可加仓" : "暂停不动";
    buyRef = `≤ ${{item.px_start.toFixed(d)}} (跌破${{item.start_th}}%)`;
    tpRef = item.tp_prices.map(t => `${{t.pct}}%≥${{t.px.toFixed(d)}}`).join(" ｜ ");
  }} else {{
    pnl = (item.close / cost - 1) * 100;
    pnlStr = (pnl >= 0 ? "+" : "") + pnl.toFixed(2) + "%";

    const stepPx = cost * (1 - item.step_drop / 100);
    const dropOk = item.step_drop > 0 ? (item.close <= stepPx) : true;
    const effBuyPx = item.step_drop > 0 ? Math.min(item.px_add, stepPx) : item.px_add;

    let hasRearmed = true, cdOk = true, cdLeft = 0;
    if (lastDate) {{
      const after = item.history.filter(h => h[0] > lastDate);
      hasRearmed = after.some(h => h[1] > item.add_th);
      cdOk = after.length >= item.cooldown;
      cdLeft = Math.max(0, item.cooldown - after.length);
    }}

    if (item.pct >= item.tp_trigger && item.close > cost) {{
      status = "开始止盈";
    }} else if (item.pct <= item.add_th && hasRearmed && cdOk && dropOk) {{
      status = "可加仓";
    }} else {{
      status = "暂停不动";
    }}

    if (!lastDate) {{
      buyRef = `≤ ${{effBuyPx.toFixed(d)}} (未填日期,按${{item.add_th}}%计)`;
    }} else if (!hasRearmed) {{
      buyRef = `需先站上${{item.add_th}}%武装 (≤${{effBuyPx.toFixed(d)}})`;
    }} else if (!cdOk) {{
      buyRef = `冷却剩${{cdLeft}}日 (≤${{effBuyPx.toFixed(d)}})`;
    }} else {{
      buyRef = `≤ ${{effBuyPx.toFixed(d)}} (已武装)`;
    }}

    tpRef = item.tp_prices.map(t => `${{t.pct}}%≥${{Math.max(t.px, cost).toFixed(d)}}`).join(" ｜ ");
  }}

  return {{ status, pnl, pnlStr, buyRef, tpRef }};
}}

function evalUS(item, saved) {{
  const cost = parseFloat(saved?.cost);
  const d = item.dec;
  const hasCost = !isNaN(cost) && cost > 0;

  let status, pnl = null, pnlStr = "-", buyRef, tpRef;

  if (!hasCost) {{
    if (item.pct <= item.buy_th) status = "可以抄底";
    else if (item.pct >= item.tp_trigger) status = "逐步止盈";
    else status = "正常持有";

    buyRef = item.buy_prices.map(b => `${{b.pct}}%≤${{b.px.toFixed(d)}}`).join(" ｜ ");
    tpRef = item.tp_prices.map(t => `${{t.pct}}%≥${{t.px.toFixed(d)}}`).join(" ｜ ");
  }} else {{
    pnl = (item.close / cost - 1) * 100;
    pnlStr = (pnl >= 0 ? "+" : "") + pnl.toFixed(2) + "%";
    const stepPx = cost * (1 - item.step_drop / 100);

    if (item.pct >= item.tp_trigger && item.close > cost) status = "逐步止盈";
    else if (item.pct <= item.buy_th && item.close <= stepPx) status = "可以抄底";
    else status = "正常持有";

    buyRef = `阶梯≤${{stepPx.toFixed(d)}}(-${{item.step_drop}}%) ｜ ` +
             item.buy_prices.map(b => `${{b.pct}}%≤${{b.px.toFixed(d)}}`).join(" ｜ ");
    tpRef = item.tp_prices.map(t => `${{t.pct}}%≥${{Math.max(t.px, cost).toFixed(d)}}`).join(" ｜ ");
  }}

  return {{ status, pnl, pnlStr, buyRef, tpRef }};
}}

function renderAll() {{
  const positions = loadPositions();
  const actions = [];

  // 渲染 A股 & 中概
  let cnHtml = "";
  for (const item of DATA.cn) {{
    const saved = positions[item.key] || {{ cost: "", date: "" }};
    const res = evalCN(item, saved);
    if (res.status !== "暂停不动") actions.push(`<b>${{item.name}}</b>：${{res.status}}（现价 ${{item.close.toFixed(item.dec)}}，分位 ${{item.pct.toFixed(2)}}%）`);

    const [bStyle, bLabel] = BADGES[res.status];
    const biasColor = item.bias >= 0 ? "#d93025" : "#188038";
    const pnlColor = res.pnl === null ? "#5f6368" : (res.pnl >= 0 ? "#d93025" : "#188038");
    const step = item.dec === 3 ? "0.001" : "0.01";

    cnHtml += `
      <tr>
        <td><b>${{item.name}}</b><div class="sub">${{item.key}}</div></td>
        <td><span class="badge" style="${{bStyle}}">${{bLabel}}</span></td>
        <td><b>${{item.close.toFixed(item.dec)}}</b><div class="sub">${{item.date}}</div></td>
        <td style="color:${{biasColor}};font-weight:600;">${{item.bias >= 0 ? "+" : ""}}${{item.bias.toFixed(2)}}%</td>
        <td><b>${{item.pct.toFixed(2)}}%</b><div class="sub">${{item.start_th}}%启 / ${{item.add_th}}%停</div></td>
        <td>
          <div class="cost-box">
            <div class="inp-row">
              <input type="number" step="${{step}}" placeholder="空仓" value="${{saved.cost || ''}}"
                     onchange="savePosition('${{item.key}}','cost',this.value)">
              ${{saved.cost ? `<button class="clear-btn" onclick="clearPosition('${{item.key}}')">清</button>` : ""}}
            </div>
            <input type="date" value="${{saved.date || ''}}"
                   onchange="savePosition('${{item.key}}','date',this.value)">
          </div>
        </td>
        <td style="color:${{pnlColor}};font-weight:600;">${{res.pnlStr}}</td>
        <td>${{res.buyRef}}</td>
        <td>${{res.tpRef}}</td>
      </tr>`;
  }}
  document.getElementById("cn-tbody").innerHTML = cnHtml;

  // 渲染 美股
  let usHtml = "";
  for (const item of DATA.us) {{
    const saved = positions[item.key] || {{ cost: "" }};
    const res = evalUS(item, saved);
    if (res.status !== "正常持有") actions.push(`<b>${{item.name}}</b>：${{res.status}}（现价 ${{item.close.toFixed(item.dec)}}，分位 ${{item.pct.toFixed(2)}}%）`);

    const [bStyle, bLabel] = BADGES[res.status];
    const biasColor = item.bias >= 0 ? "#d93025" : "#188038";
    const pnlColor = res.pnl === null ? "#5f6368" : (res.pnl >= 0 ? "#d93025" : "#188038");

    usHtml += `
      <tr>
        <td><b>${{item.name}}</b><div class="sub">${{item.key}}</div></td>
        <td><span class="badge" style="${{bStyle}}">${{bLabel}}</span></td>
        <td><b>${{item.close.toFixed(item.dec)}}</b><div class="sub">${{item.date}}</div></td>
        <td style="color:${{biasColor}};font-weight:600;">${{item.bias >= 0 ? "+" : ""}}${{item.bias.toFixed(2)}}%</td>
        <td><b>${{item.pct.toFixed(2)}}%</b><div class="sub">≤${{item.buy_th}}%抄底 / ≥${{item.tp_trigger}}%止盈</div></td>
        <td>
          <div class="inp-row">
            <input type="number" step="0.01" placeholder="空仓" value="${{saved.cost || ''}}"
                   onchange="savePosition('${{item.key}}','cost',this.value)">
            ${{saved.cost ? `<button class="clear-btn" onclick="clearPosition('${{item.key}}')">清</button>` : ""}}
          </div>
        </td>
        <td style="color:${{pnlColor}};font-weight:600;">${{res.pnlStr}}</td>
        <td>${{res.buyRef}}</td>
        <td>${{res.tpRef}}</td>
      </tr>`;
  }}
  document.getElementById("us-tbody").innerHTML = usHtml;

  // 渲染顶部横幅
  const banner = document.getElementById("banner");
  if (actions.length > 0) {{
    banner.style.background = "#fff4e5";
    banner.style.borderLeft = "4px solid #f9ab00";
    banner.innerHTML = "⚡ 今日需关注：" + actions.join(" &nbsp;|&nbsp; ");
  }} else {{
    banner.style.background = "#f1f3f4";
    banner.style.borderLeft = "4px solid #bdc1c6";
    banner.innerHTML = "✅ 今日 7 只 ETF 均无操作信号，按兵不动即可。";
  }}
}}

renderAll();
</script>
</body>
</html>
"""


def main():
    bs_ok = False
    try:
        lg = bs.login()
        bs_ok = (lg.error_code == "0")
    except Exception:
        bs_ok = False

    cn_data = [build_cn_payload(cfg, bs_ok) for cfg in CN_WATCHLIST]
    if bs_ok:
        bs.logout()

    us_data = [build_us_payload(cfg) for cfg in US_WATCHLIST]

    bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    html = render_html(cn_data, us_data, bj_now)
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"已生成可交互监控页面 index.html（{bj_now} 北京时间）")


if __name__ == "__main__":
    main()
