import os
from datetime import datetime, timezone, timedelta
import baostock as bs
import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. 【日常唯一需要维护的区域】7大ETF实盘持仓登记表
# ==========================================
# 规则：
#   - 当前空仓：填 None
#   - 当前持仓：填 {"cost": 你的ETF真实均价, "last_date": "最后一次买入日期"}
#   - 全部清仓后：改回 None
MY_POSITIONS = {
    "510300": None,  # 沪深300ETF  示例: {"cost": 3.950, "last_date": "2026-11-25"}
    "510500": None,  # 中证500ETF
    "512100": None,  # 中证1000ETF
    "159915": None,  # 创业板ETF
    "513050": None,  # 中概互联ETF
    "SPY":    None,  # 标普500ETF  示例: {"cost": 580.50, "last_date": "2026-12-01"}
    "QQQ":    None,  # 纳指100ETF
}

# ==========================================
# 2. A股与中概参数（底层指数算全历史分位，自动折算为ETF价格）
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
# 3. 美股宽基参数（直接基于 SPY / QQQ 全历史，耐心等 80/90 止盈）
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


def evaluate_cn_target(cfg, bs_ok):
    # 1. 拉取底层指数全历史算分位
    idx_df = fetch_series(cfg["idx_bs"], cfg["idx_yf"], cfg["start"], cfg["idx_adj"], bs_ok)
    idx_df["ma250"] = idx_df["close"].rolling(MA_WINDOW).mean()
    idx_df["bias"] = (idx_df["close"] - idx_df["ma250"]) / idx_df["ma250"] * 100
    idx_df = idx_df.dropna(subset=["bias"]).reset_index(drop=True)
    idx_df["bias_pct"] = idx_df["bias"].expanding(min_periods=cfg["min_p"]).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True
    )
    valid = idx_df.dropna(subset=["bias_pct"]).reset_index(drop=True)

    last_row = valid.iloc[-1]
    last_dt = last_row["date"].strftime("%Y-%m-%d")
    idx_px = float(last_row["close"])
    idx_ma = float(last_row["ma250"])
    last_bias = float(last_row["bias"])
    last_pct = float(last_row["bias_pct"])

    # 2. 拉取对应 ETF 最新价格（用于实盘折算与均价对比）
    if cfg["etf_bs"] == cfg["idx_bs"]:
        etf_px = idx_px
    else:
        recent_start = (last_row["date"] - timedelta(days=45)).strftime("%Y-%m-%d")
        etf_df = fetch_series(cfg["etf_bs"], cfg["etf_yf"], recent_start, "2", bs_ok)
        etf_px = float(etf_df["close"].iloc[-1])

    # 指数点位 -> ETF 价格折算函数
    def to_etf_px(pct_level):
        target_bias = np.percentile(idx_df["bias"], pct_level)
        target_idx = idx_ma * (1.0 + target_bias / 100.0)
        return etf_px * (target_idx / idx_px)

    d = cfg["dec"]
    px_start = to_etf_px(cfg["start_th"])
    px_add = to_etf_px(cfg["add_th"])

    pos = MY_POSITIONS.get(cfg["etf_key"])
    if not pos or not pos.get("cost"):
        status = "可加仓" if last_pct <= cfg["start_th"] else "暂停不动"
        cost_str, pnl, pnl_str = "空仓", None, "-"
        buy_ref = f"≤ {px_start:.{d}f} (跌破{cfg['start_th']:.0f}%)"
        tp_ref = " ｜ ".join(f"{t}%≥{to_etf_px(t):.{d}f}" for t in cfg["tp_refs"])
    else:
        avg_cost = float(pos["cost"])
        last_buy_dt = pd.to_datetime(pos["last_date"])
        after_df = valid[valid["date"] > last_buy_dt]

        days_since = len(after_df)
        has_rearmed = bool((after_df["bias_pct"] > cfg["add_th"]).any()) if days_since > 0 else False
        cd_ok = (days_since >= cfg["cooldown"])
        step_px = avg_cost * (1.0 - cfg["step_drop"] / 100.0)
        drop_ok = (etf_px <= step_px) if cfg["step_drop"] > 0 else True

        pnl = (etf_px / avg_cost - 1.0) * 100.0
        cost_str = f"{avg_cost:.{d}f}"
        pnl_str = f"{pnl:+.2f}%"

        if last_pct >= cfg["tp_trigger"] and etf_px > avg_cost:
            status = "开始止盈"
        elif last_pct <= cfg["add_th"] and has_rearmed and cd_ok and drop_ok:
            status = "可加仓"
        else:
            status = "暂停不动"

        eff_buy_px = min(px_add, step_px) if cfg["step_drop"] > 0 else px_add
        if has_rearmed and cd_ok:
            buy_ref = f"≤ {eff_buy_px:.{d}f} (已武装)"
        elif not has_rearmed:
            buy_ref = f"需先站上{cfg['add_th']:.0f}%武装 (≤{eff_buy_px:.{d}f})"
        else:
            buy_ref = f"冷却剩{cfg['cooldown'] - days_since}日 (≤{eff_buy_px:.{d}f})"

        tp_parts = []
        for t in cfg["tp_refs"]:
            t_px = max(to_etf_px(t), avg_cost)  # 盈利保护：不低于实盘均价
            tp_parts.append(f"{t}%≥{t_px:.{d}f}")
        tp_ref = " ｜ ".join(tp_parts)

    return {
        "name": cfg["name"],
        "code": cfg["etf_key"],
        "date": last_dt,
        "close": f"{etf_px:.{d}f}",
        "bias": last_bias,
        "bias_str": f"{last_bias:+.2f}%",
        "pct_str": f"{last_pct:.2f}%",
        "rule": f"{cfg['start_th']:.0f}%启 / {cfg['add_th']:.0f}%停",
        "cost": cost_str,
        "pnl": pnl,
        "pnl_str": pnl_str,
        "status": status,
        "buy_ref": buy_ref,
        "tp_ref": tp_ref,
    }


def evaluate_us_target(cfg):
    df = fetch_series(None, cfg["yf"], cfg["start"], None, False)
    df["ma250"] = df["close"].rolling(MA_WINDOW).mean()
    df["bias"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
    df = df.dropna(subset=["bias"]).reset_index(drop=True)

    d = cfg["dec"]
    last_row = df.iloc[-1]
    last_dt = last_row["date"].strftime("%Y-%m-%d")
    etf_px = float(last_row["close"])
    etf_ma = float(last_row["ma250"])
    last_bias = float(last_row["bias"])
    last_pct = float((df["bias"] <= last_bias).mean() * 100.0)

    def to_px(pct_level):
        return etf_ma * (1.0 + np.percentile(df["bias"], pct_level) / 100.0)

    pos = MY_POSITIONS.get(cfg["etf_key"])
    if not pos or not pos.get("cost"):
        cost_str, pnl, pnl_str = "空仓", None, "-"
        if last_pct <= cfg["buy_th"]:
            status = "可以抄底"
        elif last_pct >= cfg["tp_trigger"]:
            status = "逐步止盈"
        else:
            status = "正常持有"

        buy_ref = " ｜ ".join(f"{t}%≤{to_px(t):.{d}f}" for t in cfg["buy_refs"])
        tp_ref = " ｜ ".join(f"{t}%≥{to_px(t):.{d}f}" for t in cfg["tp_refs"])
    else:
        avg_cost = float(pos["cost"])
        pnl = (etf_px / avg_cost - 1.0) * 100.0
        cost_str = f"{avg_cost:.{d}f}"
        pnl_str = f"{pnl:+.2f}%"
        step_px = avg_cost * (1.0 - cfg["step_drop"] / 100.0)

        if last_pct >= cfg["tp_trigger"] and etf_px > avg_cost:
            status = "逐步止盈"
        elif last_pct <= cfg["buy_th"] and etf_px <= step_px:
            status = "可以抄底"
        else:
            status = "正常持有"

        buy_parts = [f"阶梯≤{step_px:.{d}f}(-{cfg['step_drop']:.0f}%)"] + [
            f"{t}%≤{to_px(t):.{d}f}" for t in cfg["buy_refs"]
        ]
        buy_ref = " ｜ ".join(buy_parts)
        tp_ref = " ｜ ".join(f"{t}%≥{max(to_px(t), avg_cost):.{d}f}" for t in cfg["tp_refs"])

    return {
        "name": cfg["name"],
        "code": cfg["etf_key"],
        "date": last_dt,
        "close": f"{etf_px:.{d}f}",
        "bias": last_bias,
        "bias_str": f"{last_bias:+.2f}%",
        "pct_str": f"{last_pct:.2f}%",
        "rule": f"≤{cfg['buy_th']:.0f}%抄底 / ≥{cfg['tp_trigger']:.0f}%止盈",
        "cost": cost_str,
        "pnl": pnl,
        "pnl_str": pnl_str,
        "status": status,
        "buy_ref": buy_ref,
        "tp_ref": tp_ref,
    }


def render_html(cn_records, us_records, update_time):
    badge_map = {
        "可加仓":   ("background:#fce8e6;color:#c5221f;border:1px solid #f5c2c0;", "🔴 可加仓"),
        "可以抄底": ("background:#fce8e6;color:#c5221f;border:1px solid #f5c2c0;", "🔴 可以抄底"),
        "暂停不动": ("background:#f1f3f4;color:#5f6368;border:1px solid #dadce0;", "⏸️ 暂停不动"),
        "正常持有": ("background:#f1f3f4;color:#5f6368;border:1px solid #dadce0;", "⏸️ 正常持有"),
        "开始止盈": ("background:#e6f4ea;color:#137333;border:1px solid #b7dfbf;", "🟢 开始止盈"),
        "逐步止盈": ("background:#e6f4ea;color:#137333;border:1px solid #b7dfbf;", "🟢 逐步止盈"),
    }

    action_items = (
        [r for r in cn_records if r["status"] != "暂停不动"] +
        [r for r in us_records if r["status"] != "正常持有"]
    )
    if action_items:
        banner_bg, banner_border = "#fff4e5", "#f9ab00"
        lines = " &nbsp;|&nbsp; ".join(
            f"<b>{r['name']}</b>：{r['status']}（现价 {r['close']}，分位 {r['pct_str']}）"
            for r in action_items
        )
        banner_text = f"⚡ 今日需关注：{lines}"
    else:
        banner_bg, banner_border = "#f1f3f4", "#bdc1c6"
        banner_text = "✅ 今日 7 只 ETF 均无操作信号，按兵不动即可。"

    def build_rows(records):
        html_rows = ""
        for r in records:
            style, label = badge_map[r["status"]]
            bias_color = "#d93025" if r["bias"] >= 0 else "#188038"
            pnl_color = "#5f6368" if r["pnl"] is None else ("#d93025" if r["pnl"] >= 0 else "#188038")
            html_rows += f"""
            <tr>
              <td><b>{r['name']}</b><div class="sub">{r['code']}</div></td>
              <td><span class="badge" style="{style}">{label}</span></td>
              <td><b>{r['close']}</b><div class="sub">{r['date']}</div></td>
              <td style="color:{bias_color};font-weight:600;">{r['bias_str']}</td>
              <td><b>{r['pct_str']}</b><div class="sub">{r['rule']}</div></td>
              <td>{r['cost']}</td>
              <td style="color:{pnl_color};font-weight:600;">{r['pnl_str']}</td>
              <td>{r['buy_ref']}</td>
              <td>{r['tp_ref']}</td>
            </tr>
            """
        return html_rows

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>中美七大ETF收盘偏离分位监控</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8f9fa; color:#202124; margin:0; padding:20px; }}
  .wrap {{ max-width:1240px; margin:0 auto; background:#fff; border-radius:12px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  h2 {{ margin:26px 0 10px; font-size:16px; color:#3c4043; border-left:3px solid #1a73e8; padding-left:10px; }}
  .meta {{ color:#5f6368; font-size:13px; margin-bottom:16px; }}
  .banner {{ padding:14px 16px; border-radius:8px; border-left:4px solid {banner_border}; background:{banner_bg}; font-size:15px; margin-bottom:18px; line-height:1.6; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; white-space:nowrap; }}
  th, td {{ padding:12px 10px; text-align:left; border-bottom:1px solid #eceff1; }}
  th {{ background:#f8f9fa; color:#5f6368; font-weight:600; font-size:13px; }}
  .sub {{ font-size:12px; color:#80868b; margin-top:2px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:13px; font-weight:600; }}
  .foot {{ margin-top:18px; font-size:12px; color:#80868b; line-height:1.7; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>中美七大 ETF 收盘偏离分位监控</h1>
  <div class="meta">更新时间：{update_time}（北京时间） | 口径：250日均线全历史扩张分位 · 价格全部锚定实盘ETF（红涨绿跌）</div>
  <div class="banner">{banner_text}</div>

  <h2>一、A股与中概 ETF（波段止盈：50%先跑一部分，80% / 90%继续）</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>ETF标的</th><th>操作状态</th><th>ETF收盘价</th><th>MA250偏离</th>
          <th>全历史分位</th><th>实盘均价</th><th>浮盈亏</th><th>加仓参考价(ETF)</th><th>分批止盈参考价(50%/80%/90%)</th>
        </tr>
      </thead>
      <tbody>{build_rows(cn_records)}</tbody>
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
      <tbody>{build_rows(us_records)}</tbody>
    </table>
  </div>

  <div class="foot">
    操作说明：在券商成交后，更新 <code>monitor.py</code> 顶部 <code>MY_POSITIONS</code>（直接填 ETF 真实均价与最后买入日，清仓改回 <code>None</code>）。所有止盈参考价均内置盈利保护（不低于实盘均价）。
  </div>
</div>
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

    cn_records = [evaluate_cn_target(cfg, bs_ok) for cfg in CN_WATCHLIST]

    if bs_ok:
        bs.logout()

    us_records = [evaluate_us_target(cfg) for cfg in US_WATCHLIST]

    bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    html = render_html(cn_records, us_records, bj_now)
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

    md_lines = [
        f"### 中美七大 ETF 收盘偏离分位监控（{bj_now} 北京时间）",
        "",
        "#### 一、A股与中概 ETF（50% / 80% / 90% 波段止盈）",
        "| ETF | 状态 | 收盘价 | 偏离率 | 分位 | 实盘均价 | 浮盈亏 | 加仓参考价 | 止盈参考价 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in cn_records:
        md_lines.append(
            f"| {r['name']} | **{r['status']}** | {r['close']} ({r['date']}) | {r['bias_str']} | "
            f"{r['pct_str']} | {r['cost']} | {r['pnl_str']} | {r['buy_ref']} | {r['tp_ref']} |"
        )

    md_lines += [
        "",
        "#### 二、美股宽基 ETF（80% / 90% 逐步止盈）",
        "| ETF | 状态 | 收盘价 | 偏离率 | 分位 | 实盘均价 | 浮盈亏 | 抄底/加仓参考价 | 止盈参考价 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in us_records:
        md_lines.append(
            f"| {r['name']} | **{r['status']}** | {r['close']} ({r['date']}) | {r['bias_str']} | "
            f"{r['pct_str']} | {r['cost']} | {r['pnl_str']} | {r['buy_ref']} | {r['tp_ref']} |"
        )

    md_text = "\n".join(md_lines)
    print(md_text)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(md_text + "\n")


if __name__ == "__main__":
    main()
