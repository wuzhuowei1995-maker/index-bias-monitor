import os
from datetime import datetime, timezone, timedelta
import baostock as bs
import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. 【A股/中概】你的真实持仓登记表（美股无需登记）
# ==========================================
# 规则：
#   - 当前空仓：填 None
#   - 当前持仓：填 {"cost": 你的真实持仓均价, "last_date": "最后一次实际买入日期"}
#   - 触发止盈全部卖出后：改回 None
MY_POSITIONS = {
    "sh.000300": None,  # 示例：{"cost": 3898.24, "last_date": "2026-11-25"}
    "sh.000905": None,
    "sh.000852": None,
    "sz.399006": None,
    "sh.513050": None,
}

# ==========================================
# 2. A股与中概定型参数（3状态持仓跟踪）
# ==========================================
CN_WATCHLIST = [
    {"name": "沪深300",    "bs": "sh.000300", "yf": "000300.SS", "adj": "3", "start": "2005-04-08", "min_p": 750, "start_th": 10.0, "add_th": 15.0, "cooldown": 10, "step_drop": 0.0, "dec": 2},
    {"name": "中证500",    "bs": "sh.000905", "yf": "000905.SS", "adj": "3", "start": "2005-01-01", "min_p": 750, "start_th": 10.0, "add_th": 15.0, "cooldown": 10, "step_drop": 0.0, "dec": 2},
    {"name": "中证1000",   "bs": "sh.000852", "yf": "000852.SS", "adj": "3", "start": "2005-01-01", "min_p": 750, "start_th": 5.0,  "add_th": 10.0, "cooldown": 10, "step_drop": 0.0, "dec": 2},
    {"name": "创业板指",   "bs": "sz.399006", "yf": "399006.SZ", "adj": "3", "start": "2010-06-01", "min_p": 750, "start_th": 1.0,  "add_th": 5.0,  "cooldown": 10, "step_drop": 0.0, "dec": 2},
    {"name": "中概互联ETF", "bs": "sh.513050", "yf": "513050.SS", "adj": "2", "start": "2017-01-01", "min_p": 500, "start_th": 5.0,  "add_th": 5.0,  "cooldown": 20, "step_drop": 8.0, "dec": 3},
]

# ==========================================
# 3. 美股宽基极简参数（仅看抄底与逐步止盈分位）
# ==========================================
US_WATCHLIST = [
    {
        "name": "标普500",
        "code": "^GSPC",
        "yf": "^GSPC",
        "start": "1927-01-01",
        "buy_th": 20.0,             # <= 20% 提示“可以抄底”
        "tp_th": 80.0,              # >= 80% 提示“逐步止盈”
        "buy_refs": [20, 10, 5],    # 梯度抄底参考分位
        "tp_refs": [80, 90],        # 逐步止盈参考分位
        "dec": 2,
    },
    {
        "name": "纳指100 (QQQ)",
        "code": "QQQ",
        "yf": "QQQ",
        "start": "1999-01-01",
        "buy_th": 20.0,             # <= 20% 提示“可以抄底”
        "tp_th": 85.0,              # >= 85% 提示“逐步止盈”（想提前可改为 80.0）
        "buy_refs": [20, 15, 10],   # 梯度抄底参考分位
        "tp_refs": [80, 90],        # 逐步止盈参考分位
        "dec": 2,
    },
]

MA_WINDOW = 250
CN_TP_PCT = 50.0


def fetch_cn_data(cfg, bs_ok):
    rows = []
    if bs_ok:
        try:
            rs = bs.query_history_k_data_plus(
                cfg["bs"], "date,close",
                start_date=cfg["start"], end_date="",
                frequency="d", adjustflag=cfg["adj"]
            )
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except Exception:
            rows = []

    if len(rows) > 300:
        df = pd.DataFrame(rows, columns=["date", "close"])
    else:
        raw = yf.download(cfg["yf"], start=cfg["start"], auto_adjust=True, progress=False)
        if raw.empty:
            raise RuntimeError(f"无法获取 {cfg['name']} 数据")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Close"]].dropna().reset_index()
        df.columns = ["date", "close"]

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def fetch_us_data(cfg):
    raw = yf.download(cfg["yf"], start=cfg["start"], auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(f"无法获取 {cfg['name']} ({cfg['yf']}) 数据")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Close"]].dropna().reset_index()
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def evaluate_cn_target(cfg, bs_ok):
    df = fetch_cn_data(cfg, bs_ok)
    df["ma250"] = df["close"].rolling(MA_WINDOW).mean()
    df["bias"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
    df = df.dropna(subset=["bias"]).reset_index(drop=True)

    df["bias_pct"] = df["bias"].expanding(min_periods=cfg["min_p"]).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True
    )
    valid = df.dropna(subset=["bias_pct"]).reset_index(drop=True)

    d = cfg["dec"]
    last_row = valid.iloc[-1]
    last_dt = last_row["date"].strftime("%Y-%m-%d")
    last_px = float(last_row["close"])
    last_ma = float(last_row["ma250"])
    last_bias = float(last_row["bias"])
    last_pct = float(last_row["bias_pct"])

    b_start = np.percentile(df["bias"], cfg["start_th"])
    b_add = np.percentile(df["bias"], cfg["add_th"])
    b_tp = np.percentile(df["bias"], CN_TP_PCT)

    px_start = last_ma * (1.0 + b_start / 100.0)
    px_add = last_ma * (1.0 + b_add / 100.0)
    px_tp = last_ma * (1.0 + b_tp / 100.0)

    pos = MY_POSITIONS.get(cfg["bs"])

    if not pos or not pos.get("cost"):
        status = "可加仓" if last_pct <= cfg["start_th"] else "暂停不动"
        cost_str = "空仓"
        pnl = None
        pnl_str = "-"
        buy_ref = f"≤ {px_start:.{d}f} (跌破{cfg['start_th']:.0f}%)"
        tp_ref = "-"
    else:
        avg_cost = float(pos["cost"])
        last_buy_dt = pd.to_datetime(pos["last_date"])
        after_df = valid[valid["date"] > last_buy_dt]

        days_since_buy = len(after_df)
        has_rearmed = bool((after_df["bias_pct"] > cfg["add_th"]).any()) if days_since_buy > 0 else False
        cd_ok = (days_since_buy >= cfg["cooldown"])
        drop_ok = True
        if cfg["step_drop"] > 0:
            drop_ok = (last_px <= avg_cost * (1.0 - cfg["step_drop"] / 100.0))

        pnl = (last_px / avg_cost - 1.0) * 100.0
        cost_str = f"{avg_cost:.{d}f}"
        pnl_str = f"{pnl:+.2f}%"

        if last_pct >= CN_TP_PCT and last_px > avg_cost:
            status = "开始止盈"
        elif last_pct <= cfg["add_th"] and has_rearmed and cd_ok and drop_ok:
            status = "可加仓"
        else:
            status = "暂停不动"

        target_buy_px = min(px_add, avg_cost * (1.0 - cfg["step_drop"] / 100.0)) if cfg["step_drop"] > 0 else px_add
        if has_rearmed and cd_ok:
            buy_ref = f"≤ {target_buy_px:.{d}f} (已武装)"
        elif not has_rearmed:
            buy_ref = f"需先站上{cfg['add_th']:.0f}%武装"
        else:
            buy_ref = f"冷却中(剩{cfg['cooldown'] - days_since_buy}日)"

        tp_ref = f"≥ {max(px_tp, avg_cost):.{d}f} (50%且盈利)"

    return {
        "name": cfg["name"],
        "code": cfg["bs"],
        "date": last_dt,
        "close": f"{last_px:.{d}f}",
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
    df = fetch_us_data(cfg)
    df["ma250"] = df["close"].rolling(MA_WINDOW).mean()
    df["bias"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
    df = df.dropna(subset=["bias"]).reset_index(drop=True)

    d = cfg["dec"]
    last_row = df.iloc[-1]
    last_dt = last_row["date"].strftime("%Y-%m-%d")
    last_px = float(last_row["close"])
    last_ma = float(last_row["ma250"])
    last_bias = float(last_row["bias"])
    # 截至最新一日的全历史分位，等价于全序列中 <= 当前偏离率的比例
    last_pct = float((df["bias"] <= last_bias).mean() * 100.0)

    if last_pct <= cfg["buy_th"]:
        status = "可以抄底"
    elif last_pct >= cfg["tp_th"]:
        status = "逐步止盈"
    else:
        status = "正常持有"

    buy_parts = []
    for th in cfg["buy_refs"]:
        px_val = last_ma * (1.0 + np.percentile(df["bias"], th) / 100.0)
        buy_parts.append(f"{th}%≤{px_val:.{d}f}")

    tp_parts = []
    for th in cfg["tp_refs"]:
        px_val = last_ma * (1.0 + np.percentile(df["bias"], th) / 100.0)
        tp_parts.append(f"{th}%≥{px_val:.{d}f}")

    return {
        "name": cfg["name"],
        "code": cfg["code"],
        "date": last_dt,
        "close": f"{last_px:.{d}f}",
        "bias": last_bias,
        "bias_str": f"{last_bias:+.2f}%",
        "pct_str": f"{last_pct:.2f}%",
        "rule": f"≤{cfg['buy_th']:.0f}%抄底 / ≥{cfg['tp_th']:.0f}%止盈",
        "status": status,
        "buy_ref": " ｜ ".join(buy_parts),
        "tp_ref": " ｜ ".join(tp_parts),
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
        banner_bg = "#fff4e5"
        banner_border = "#f9ab00"
        lines = " &nbsp;|&nbsp; ".join(
            f"<b>{r['name']}</b>：{r['status']}（现价 {r['close']}，分位 {r['pct_str']}）"
            for r in action_items
        )
        banner_text = f"⚡ 今日需关注：{lines}"
    else:
        banner_bg = "#f1f3f4"
        banner_border = "#bdc1c6"
        banner_text = "✅ 今日 7 只标的均无操作信号，按兵不动即可。"

    cn_rows_html = ""
    for r in cn_records:
        style, label = badge_map[r["status"]]
        bias_color = "#d93025" if r["bias"] >= 0 else "#188038"
        pnl_color = "#5f6368" if r["pnl"] is None else ("#d93025" if r["pnl"] >= 0 else "#188038")
        cn_rows_html += f"""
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

    us_rows_html = ""
    for r in us_records:
        style, label = badge_map[r["status"]]
        bias_color = "#d93025" if r["bias"] >= 0 else "#188038"
        us_rows_html += f"""
        <tr>
          <td><b>{r['name']}</b><div class="sub">{r['code']}</div></td>
          <td><span class="badge" style="{style}">{label}</span></td>
          <td><b>{r['close']}</b><div class="sub">{r['date']}</div></td>
          <td style="color:{bias_color};font-weight:600;">{r['bias_str']}</td>
          <td><b>{r['pct_str']}</b><div class="sub">{r['rule']}</div></td>
          <td>{r['buy_ref']}</td>
          <td>{r['tp_ref']}</td>
        </tr>
        """

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>中美七大指数偏离分位监控</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8f9fa; color:#202124; margin:0; padding:20px; }}
  .wrap {{ max-width:1120px; margin:0 auto; background:#fff; border-radius:12px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  h2 {{ margin:26px 0 10px; font-size:16px; color:#3c4043; border-left:3px solid #1a73e8; padding-left:10px; }}
  .meta {{ color:#5f6368; font-size:13px; margin-bottom:16px; }}
  .banner {{ padding:14px 16px; border-radius:8px; border-left:4px solid {banner_border}; background:{banner_bg}; font-size:15px; margin-bottom:18px; line-height:1.6; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; white-space:nowrap; }}
  th, td {{ padding:12px 10px; text-align:left; border-bottom:1px solid #eceff1; }}
  th {{ background:#f8f9fa; color:#5f6368; font-weight:600; font-size:13px; }}
  .sub {{ font-size:12px; color:#80868b; margin-top:2px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:13px; font-weight:600; }}
  .foot {{ margin-top:18px; font-size:12px; color:#80868b; line-height:1.7; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>中美七大指数收盘偏离分位监控</h1>
  <div class="meta">更新时间：{update_time}（北京时间） | 口径：250日均线全历史扩张分位（红涨绿跌）</div>
  <div class="banner">{banner_text}</div>

  <h2>一、A股与中概（锚定实盘持仓：可加仓 / 暂停不动 / 开始止盈）</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>标的</th><th>操作状态</th><th>最新收盘</th><th>MA250偏离</th>
          <th>全历史分位</th><th>实盘均价</th><th>浮盈亏</th><th>下次加仓条件</th><th>止盈参考价</th>
        </tr>
      </thead>
      <tbody>{cn_rows_html}</tbody>
    </table>
  </div>

  <h2>二、美股宽基（极简区间：可以抄底 / 正常持有 / 逐步止盈）</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>标的</th><th>区间状态</th><th>最新收盘</th><th>MA250偏离</th>
          <th>全历史分位</th><th>抄底分位参考价</th><th>逐步止盈分位参考价</th>
        </tr>
      </thead>
      <tbody>{us_rows_html}</tbody>
    </table>
  </div>

  <div class="foot">
    A股/中概：成交后更新 <code>monitor.py</code> 顶部 <code>MY_POSITIONS</code>（均价与买入日，清仓改回 <code>None</code>）。<br>
    美股宽基：底仓长期持有，仅根据全历史偏离分位提示机动资金<b>可以抄底</b>（标普/QQQ ≤ 20%）与<b>逐步止盈</b>（标普 ≥ 80%、QQQ ≥ 90%）。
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
        f"### 中美七大指数收盘偏离分位监控（{bj_now} 北京时间）",
        "",
        "#### 一、A股与中概",
        "| 标的 | 操作状态 | 最新收盘 | 偏离率 | 全历史分位 | 实盘均价 | 浮盈亏 | 下次加仓条件 | 止盈参考价 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in cn_records:
        md_lines.append(
            f"| {r['name']} | **{r['status']}** | {r['close']} ({r['date']}) | {r['bias_str']} | "
            f"{r['pct_str']} | {r['cost']} | {r['pnl_str']} | {r['buy_ref']} | {r['tp_ref']} |"
        )

    md_lines += [
        "",
        "#### 二、美股宽基（抄底 / 逐步止盈分位）",
        "| 标的 | 区间状态 | 最新收盘 | 偏离率 | 全历史分位 | 抄底分位参考价 | 逐步止盈参考价 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in us_records:
        md_lines.append(
            f"| {r['name']} | **{r['status']}** | {r['close']} ({r['date']}) | {r['bias_str']} | "
            f"{r['pct_str']} | {r['buy_ref']} | {r['tp_ref']} |"
        )

    md_text = "\n".join(md_lines)
    print(md_text)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(md_text + "\n")


if __name__ == "__main__":
    main()
