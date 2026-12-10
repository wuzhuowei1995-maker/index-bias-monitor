import os
from datetime import datetime, timezone, timedelta
import baostock as bs
import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 1. 五大标的定型参数（全历史扩张口径）
# ==========================================
WATCHLIST = [
    {"name": "沪深300",    "bs": "sh.000300", "yf": "000300.SS", "adj": "3", "start": "2005-04-08", "min_p": 750, "start_th": 10.0, "add_th": 15.0, "dec": 2},
    {"name": "中证500",    "bs": "sh.000905", "yf": "000905.SS", "adj": "3", "start": "2005-01-01", "min_p": 750, "start_th": 10.0, "add_th": 15.0, "dec": 2},
    {"name": "中证1000",   "bs": "sh.000852", "yf": "000852.SS", "adj": "3", "start": "2005-01-01", "min_p": 750, "start_th": 5.0,  "add_th": 10.0, "dec": 2},
    {"name": "创业板指",   "bs": "sz.399006", "yf": "399006.SZ", "adj": "3", "start": "2010-06-01", "min_p": 750, "start_th": 1.0,  "add_th": 5.0,  "dec": 2},
    {"name": "中概互联ETF", "bs": "sh.513050", "yf": "513050.SS", "adj": "2", "start": "2017-01-01", "min_p": 500, "start_th": 5.0,  "add_th": 5.0,  "dec": 3},
]

# 【可选】覆盖实盘状态：
#   None = 自动按历史规则推算是否持仓及均价
#   0    = 强制标记当前为空仓
#   正数 = 强制标记当前持仓，且以该数值作为你的真实持仓均价（用于判断“盈利止盈”）
MY_COST = {
    "sh.000300": None,
    "sh.000905": None,
    "sh.000852": None,
    "sz.399006": None,
    "sh.513050": None,
}

MA_WINDOW = 250
TP_PCT = 50.0


def fetch_data(cfg, bs_ok):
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


def evaluate_target(cfg, bs_ok):
    df = fetch_data(cfg, bs_ok)
    df["ma250"] = df["close"].rolling(MA_WINDOW).mean()
    df["bias"] = (df["close"] - df["ma250"]) / df["ma250"] * 100
    df = df.dropna(subset=["bias"]).reset_index(drop=True)

    df["bias_pct"] = df["bias"].expanding(min_periods=cfg["min_p"]).apply(
        lambda x: (x <= x[-1]).mean() * 100, raw=True
    )
    valid = df.dropna(subset=["bias_pct"]).reset_index(drop=True)

    prices = valid["close"].to_numpy()
    pcts = valid["bias_pct"].to_numpy()
    n = len(valid)

    # 极简回放：仅用于推算当前是否持仓及理论均价
    in_round = False
    buys = []
    last_cost_idx = -9999
    override = MY_COST.get(cfg["bs"])

    status = "暂停不动"
    avg_cost = None

    for i in range(n):
        px, pct = prices[i], pcts[i]
        is_last = (i == n - 1)

        # 末日应用用户手动覆盖（若有）
        if is_last and override is not None:
            if override == 0:
                in_round = False
                buys = []
            else:
                in_round = True
                buys = [float(override)]

        if in_round:
            avg_cost = len(buys) / sum(1.0 / p for p in buys)
            if pct >= TP_PCT and px > avg_cost:
                status = "开始止盈"
                if not is_last:
                    in_round = False
                    buys = []
                    last_cost_idx = -9999
            elif pct <= cfg["add_th"]:
                status = "可加仓"
                if (not is_last) and (i - last_cost_idx >= 10):
                    buys.append(px)
                    last_cost_idx = i
            else:
                status = "暂停不动"
        else:
            avg_cost = None
            if pct <= cfg["start_th"]:
                status = "可加仓"
                in_round = True
                buys = [px]
                avg_cost = px
                last_cost_idx = i
            else:
                status = "暂停不动"

    # 汇总最新指标与参考点位
    d = cfg["dec"]
    last_dt = valid["date"].iloc[-1].strftime("%Y-%m-%d")
    last_px = prices[-1]
    last_ma = valid["ma250"].iloc[-1]
    last_bias = valid["bias"].iloc[-1]
    last_pct = pcts[-1]

    b_start = np.percentile(df["bias"], cfg["start_th"])
    b_add = np.percentile(df["bias"], cfg["add_th"])
    b_tp = np.percentile(df["bias"], TP_PCT)

    px_start = last_ma * (1.0 + b_start / 100.0)
    px_add = last_ma * (1.0 + b_add / 100.0)
    px_tp = last_ma * (1.0 + b_tp / 100.0)

    if in_round and avg_cost is not None:
        pnl = (last_px / avg_cost - 1.0) * 100.0
        cost_str = f"{avg_cost:.{d}f}"
        pnl_str = f"{pnl:+.2f}%"
        buy_ref = f"≤ {px_add:.{d}f} ({cfg['add_th']:.0f}%)"
        tp_ref = f"≥ {max(px_tp, avg_cost):.{d}f} (50%且盈利)"
    else:
        pnl = None
        cost_str = "空仓"
        pnl_str = "-"
        buy_ref = f"≤ {px_start:.{d}f} ({cfg['start_th']:.0f}%)"
        tp_ref = "-"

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


def render_html(records, update_time):
    badge_map = {
        "可加仓":   ("background:#fce8e6;color:#c5221f;border:1px solid #f5c2c0;", "🔴 可加仓"),
        "暂停不动": ("background:#f1f3f4;color:#5f6368;border:1px solid #dadce0;", "⏸️ 暂停不动"),
        "开始止盈": ("background:#e6f4ea;color:#137333;border:1px solid #b7dfbf;", "🟢 开始止盈"),
    }

    action_items = [r for r in records if r["status"] != "暂停不动"]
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
        banner_text = "✅ 今日 5 只标的均为【暂停不动】，无需操作。"

    rows_html = ""
    for r in records:
        style, label = badge_map[r["status"]]
        bias_color = "#d93025" if r["bias"] >= 0 else "#188038"  # 红涨绿跌
        if r["pnl"] is None:
            pnl_color = "#5f6368"
        else:
            pnl_color = "#d93025" if r["pnl"] >= 0 else "#188038"

        rows_html += f"""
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

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>五大指数偏离分位监控</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8f9fa; color:#202124; margin:0; padding:20px; }}
  .wrap {{ max-width:1080px; margin:0 auto; background:#fff; border-radius:12px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .meta {{ color:#5f6368; font-size:13px; margin-bottom:16px; }}
  .banner {{ padding:14px 16px; border-radius:8px; border-left:4px solid {banner_border}; background:{banner_bg}; font-size:15px; margin-bottom:18px; line-height:1.6; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; white-space:nowrap; }}
  th, td {{ padding:12px 10px; text-align:left; border-bottom:1px solid #eceff1; }}
  th {{ background:#f8f9fa; color:#5f6368; font-weight:600; font-size:13px; }}
  .sub {{ font-size:12px; color:#80868b; margin-top:2px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:13px; font-weight:600; }}
  .foot {{ margin-top:16px; font-size:12px; color:#80868b; line-height:1.6; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>五大指数收盘偏离分位监控</h1>
  <div class="meta">更新时间：{update_time}（北京时间） | 口径：250日均线全历史扩张分位 | 仅含 3 种状态：可加仓 / 暂停不动 / 开始止盈</div>
  <div class="banner">{banner_text}</div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>标的</th><th>操作状态</th><th>最新收盘</th><th>MA250偏离</th>
          <th>全历史分位</th><th>参考均价</th><th>浮盈亏</th><th>加仓参考价</th><th>止盈参考价</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
  <div class="foot">
    规则速览：跌破对应分位 → <b>可加仓</b>；突破对应分位或未盈利 → <b>暂停不动</b>；分位 ≥ 50% 且现价高于均价 → <b>开始止盈</b>（红涨绿跌）。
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

    records = [evaluate_target(cfg, bs_ok) for cfg in WATCHLIST]

    if bs_ok:
        bs.logout()

    bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    html = render_html(records, bj_now)
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)

    # 输出 Markdown 摘要到控制台及 GitHub Actions Step Summary
    md_lines = [
        f"### 五大指数收盘偏离分位监控（{bj_now} 北京时间）",
        "",
        "| 标的 | 操作状态 | 最新收盘 | 偏离率 | 全历史分位 | 规则 | 参考均价 | 浮盈亏 | 加仓参考价 | 止盈参考价 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        md_lines.append(
            f"| {r['name']} | **{r['status']}** | {r['close']} ({r['date']}) | {r['bias_str']} | "
            f"{r['pct_str']} | {r['rule']} | {r['cost']} | {r['pnl_str']} | {r['buy_ref']} | {r['tp_ref']} |"
        )
    md_text = "\n".join(md_lines)
    print(md_text)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(md_text + "\n")


if __name__ == "__main__":
    main()
