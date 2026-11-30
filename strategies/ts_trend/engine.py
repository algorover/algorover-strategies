# -*- coding: utf-8 -*-
"""engine.py — 数据下载 + 向量化回测引擎(自包含,只依赖 pandas/numpy/requests/matplotlib)。

数据源: data.binance.vision 公开数据仓库(Binance USDT 本位永续)。
- K线: 月度 zip + 当月日度 zip,1h 级别
- 资金费率: 月度 zip;最近未出月度文件的日期用各币近 14 天日均费率填充(回测报告中注明)
"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

VISION = "https://data.binance.vision/data/futures/um"
HOUR_MS = 3600_000


# ---------------------------------------------------------------- 下载与缓存

def _get(url, retries=3):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
    return None


def _read_parquet(fp, retries=3):
    """iCloud 同步盘上的缓存文件可能被按需卸载,首读触发云端拉回而偶发超时;
    重试仍失败则返回 None,调用方按缓存未命中处理(重新下载)。"""
    for i in range(retries):
        try:
            return pd.read_parquet(fp)
        except Exception:
            time.sleep(1 + i)
    return None


def _read_zip_csv(content, columns):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    header = 0 if not first.split(b",")[0].isdigit() else None
    df = pd.read_csv(io.BytesIO(raw), header=header)
    df.columns = columns[: len(df.columns)] if header is None else df.columns
    return df


def _months_between(start, end):
    out, cur = [], datetime(start.year, start.month, 1, tzinfo=timezone.utc)
    while cur <= end:
        out.append(cur.strftime("%Y-%m"))
        cur = datetime(cur.year + cur.month // 12, cur.month % 12 + 1, 1, tzinfo=timezone.utc)
    return out


KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def fetch_klines(symbol, start, end, cache_dir):
    """下载 [start, end] 的 1h K线,缓存 parquet,返回 DataFrame(ts, close, quote_volume)。"""
    cache = Path(cache_dir) / "klines"
    cache.mkdir(parents=True, exist_ok=True)
    fp = cache / f"{symbol}.parquet"
    end_ms = int(end.timestamp() * 1000)
    if fp.exists():
        df = _read_parquet(fp)
        if (df is not None and len(df) and df["ts"].max() >= end_ms
                and df["ts"].min() <= int(start.timestamp() * 1000)):
            return df
    frames = []
    last_full_month = datetime(end.year, end.month, 1, tzinfo=timezone.utc) - timedelta(days=1)
    for m in _months_between(start, last_full_month):
        c = _get(f"{VISION}/monthly/klines/{symbol}/1h/{symbol}-1h-{m}.zip")
        if c:
            frames.append(_read_zip_csv(c, KLINE_COLS))
    day = datetime(end.year, end.month, 1, tzinfo=timezone.utc)
    while day <= end:
        c = _get(f"{VISION}/daily/klines/{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip")
        if c:
            frames.append(_read_zip_csv(c, KLINE_COLS))
        day += timedelta(days=1)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"open_time": "ts"})[["ts", "close", "quote_volume"]]
    df = df.astype({"ts": "int64", "close": "float64", "quote_volume": "float64"})
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(fp, index=False)
    return df


FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def fetch_funding(symbol, start, end, cache_dir):
    """下载资金费率(仅月度文件),返回 DataFrame(ts, rate)。尾部缺失由 load_data 填充。"""
    cache = Path(cache_dir) / "funding"
    cache.mkdir(parents=True, exist_ok=True)
    fp = cache / f"{symbol}.parquet"
    if fp.exists():
        df = _read_parquet(fp)
        # 月度文件只到上个整月末,缓存若已覆盖则直接用
        last_month_end = datetime(end.year, end.month, 1, tzinfo=timezone.utc) - timedelta(hours=8)
        if df is not None and len(df) and df["ts"].max() >= int(last_month_end.timestamp() * 1000):
            return df
    frames = []
    for m in _months_between(start, end):
        c = _get(f"{VISION}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip")
        if c:
            frames.append(_read_zip_csv(c, FUNDING_COLS))
    if not frames:
        return pd.DataFrame({"ts": [], "rate": []})
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"calc_time": "ts", "last_funding_rate": "rate"})[["ts", "rate"]]
    df = df.astype({"ts": "int64", "rate": "float64"})
    df["ts"] = df["ts"] // HOUR_MS * HOUR_MS  # 事件时间戳有 +1ms 偏移,取整到小时
    df = df.groupby("ts", as_index=False)["rate"].sum().sort_values("ts")
    df.to_parquet(fp, index=False)
    return df


def load_data(symbols, start, end, cache_dir, workers=12, progress=False):
    """并发下载/加载全部币种,返回 (prices, funding) 两个小时级 DataFrame(UTC index)。

    funding 为小时矩阵:资金费率事件所在小时为费率值,其余为 0;
    月度文件之后的缺口按各币近 14 天日均费率、在每日 00/08/16 UTC 平摊填充。
    """
    idx = pd.date_range(start, end, freq="1h", tz="utc")
    prices, funding = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(fetch_klines, s, start, end, cache_dir): s for s in symbols}
        for f in as_completed(fut):
            s = fut[f]
            df = f.result()
            if df is None or not len(df):
                continue
            ser = pd.Series(df["close"].values,
                            index=pd.to_datetime(df["ts"], unit="ms", utc=True))
            prices[s] = ser.reindex(idx)
            if progress:
                print(f"  kline {s}: {len(df)} bars")
        fut = {ex.submit(fetch_funding, s, start, end, cache_dir): s for s in symbols}
        for f in as_completed(fut):
            s = fut[f]
            df = f.result()
            ser = pd.Series(0.0, index=idx)
            if len(df):
                ev = pd.Series(df["rate"].values,
                               index=pd.to_datetime(df["ts"], unit="ms", utc=True))
                ev = ev[(ev.index >= idx[0]) & (ev.index <= idx[-1])]
                ser.loc[ev.index] = ev.values
                # 尾部填充:最后一个事件之后,用近 14 天日均费率在 00/08/16 平摊
                last_ev = ev.index.max()
                tail = idx[(idx > last_ev) & (idx.hour % 8 == 0)]
                if len(tail):
                    daily = ev[ev.index > last_ev - pd.Timedelta(days=14)].sum() / 14.0
                    ser.loc[tail] = daily / 3.0
            funding[s] = ser
    cols = [s for s in symbols if s in prices]
    return pd.DataFrame(prices)[cols], pd.DataFrame(funding)[cols]


def load_quote_volume(symbols, start, end, cache_dir):
    """从已缓存的 K线 parquet 读取小时级美元成交额矩阵(用于币池定池,不触发下载)。"""
    idx = pd.date_range(start, end, freq="1h", tz="utc")
    out = {}
    for s in symbols:
        fp = Path(cache_dir) / "klines" / f"{s}.parquet"
        if not fp.exists():
            continue
        df = _read_parquet(fp)
        if df is None:
            raise RuntimeError(f"读取 {fp} 失败(重试后仍超时),请重跑")
        ser = pd.Series(df["quote_volume"].values,
                        index=pd.to_datetime(df["ts"], unit="ms", utc=True))
        out[s] = ser.reindex(idx)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 回测

def backtest(prices, weights, funding=None, fee=0.00012, slippage=0.0001,
             start=None, end=None):
    """向量化回测。

    约定: weights[t] 为 t 收盘时决定并成交的目标权重(gross ≈ 1),
    吃到 (t, t+1] 的收益;换仓成本 = |Δw| × (fee + slippage);
    资金费率事件小时,持仓多头支付 rate(负费率则收取)。
    """
    rets = prices.pct_change().fillna(0.0)
    w = weights.fillna(0.0)
    w_prev = w.shift(1).fillna(0.0)
    gross_ret = (w_prev * rets).sum(axis=1)
    turnover = (w - w_prev).abs().sum(axis=1)
    cost = turnover * (fee + slippage)
    fund_pnl = -(w_prev * funding).sum(axis=1) if funding is not None else pd.Series(0.0, index=w.index)
    net = gross_ret - cost + fund_pnl
    if start is not None:
        t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
        t0 = t0.tz_localize("utc") if t0.tz is None else t0
        t1 = t1.tz_localize("utc") if t1.tz is None else t1
        sl = slice(t0, t1)
        net, gross_ret, cost, fund_pnl, turnover = (
            x.loc[sl] for x in (net, gross_ret, cost, fund_pnl, turnover))
    equity = (1.0 + net).cumprod()
    return {
        "net": net, "equity": equity, "gross_ret": gross_ret,
        "cost": cost, "funding_pnl": fund_pnl, "turnover": turnover,
        "stats": compute_stats(net, equity, cost, fund_pnl, turnover),
    }


def compute_stats(net, equity, cost, fund_pnl, turnover):
    n = len(net)
    if n == 0 or equity.iloc[-1] <= 0:
        return {"total_return": -1.0, "sharpe": -9.0, "max_drawdown": 1.0}
    ann = 24 * 365
    total = float(equity.iloc[-1] - 1.0)
    mu, sd = float(net.mean()), float(net.std())
    dd = float((equity / equity.cummax() - 1.0).min())
    half = n // 2
    e1 = float((1 + net.iloc[:half]).prod() - 1)
    e2 = float((1 + net.iloc[half:]).prod() - 1)
    return {
        "total_return": total,
        "ann_return": float((1 + total) ** (ann / n) - 1),
        "ann_vol": sd * np.sqrt(ann),
        "sharpe": (mu / sd * np.sqrt(ann)) if sd > 0 else 0.0,
        "max_drawdown": abs(dd),
        "half1_return": e1, "half2_return": e2,
        "avg_daily_turnover": float(turnover.mean() * 24),
        "total_cost": float(cost.sum()),
        "total_funding_pnl": float(fund_pnl.sum()),
        "n_hours": n,
    }


def print_stats(res, title=""):
    s = res["stats"]
    print(f"===== {title} =====" if title else "=" * 40)
    print(f"总收益        {s['total_return']:+8.2%}")
    print(f"年化收益      {s['ann_return']:+8.2%}")
    print(f"年化波动      {s['ann_vol']:8.2%}")
    print(f"Sharpe        {s['sharpe']:8.2f}")
    print(f"最大回撤      {s['max_drawdown']:8.2%}")
    print(f"前半段/后半段 {s['half1_return']:+.2%} / {s['half2_return']:+.2%}")
    print(f"日均换手      {s['avg_daily_turnover']:8.2%}")
    print(f"总费用拖累    {s['total_cost']:8.2%}")
    print(f"资金费净贡献  {s['total_funding_pnl']:+8.2%}")


# ---------------------------------------------------------------- 绘图

INK, INK2, GRID, AXIS = "#1a1a19", "#6b6a61", "#e8e8e5", "#d5d4cc"
BLUE, RED = "#2a78d6", "#e34948"


def plot_equity(res, path, title, subtitle=""):
    """净值曲线 + 回撤,双面板静态图(浅色模式)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams["font.family"] = ["Arial Unicode MS", "Hiragino Sans GB",
                                   "Heiti TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    eq, dd = res["equity"], res["equity"] / res["equity"].cummax() - 1.0
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.2), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1], "hspace": 0.12})
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5)

    ax1.plot(eq.index, eq.values, color=BLUE, linewidth=2.0)
    ax1.annotate(f" {eq.iloc[-1] - 1:+.1%}", xy=(eq.index[-1], eq.iloc[-1]),
                 color=INK, fontsize=9.5, fontweight="bold", va="center")
    ax1.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=14)
    if subtitle:
        ax1.text(0, 1.02, subtitle, transform=ax1.transAxes, color=INK2, fontsize=8.5)
    ax1.set_ylabel("净值", color=INK2, fontsize=9)

    ax2.plot(dd.index, dd.values, color=RED, linewidth=1.2)
    ax2.fill_between(dd.index, dd.values, 0, color=RED, alpha=0.12, linewidth=0)
    ax2.set_ylabel("回撤", color=INK2, fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
