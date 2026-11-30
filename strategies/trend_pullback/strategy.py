# -*- coding: utf-8 -*-
"""趋势回调策略 (trend_pullback)

趋势回调策略:对流动性前 40 的币,价格在 336h 均线上方(处于上升趋势)且跌破 72h 均线(短线回调)时等权买入,收复 72h 均线(反弹)或跌破 336h 均线(趋势破位)时离场,每 24h 检查一次。逆势挂单买入,按 maker 费率计。

生成日期: 2026-08-20(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-21 00:00 ~ 2026-08-19 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +110.16% | 年化 +350.87% | Sharpe 2.29 | 最大回撤 28.07%
    前半段 +6.63% / 后半段 +97.10% | 日均换手 128.6% | 费用拖累 5.09%

费率与假设:
    - 挂单(maker)成交,单边费率 0.0120%,另加 0.01% 滑点
    - 每小时收盘价成交,不考虑盘口深度与冲击成本
    - 资金费率按事件小时对持仓结算;月度数据未覆盖的最近若干天
      用各币近 14 天日均费率填充
    - 参数经网格搜索产生,存在过拟合风险;已做分段收益与参数邻域检查,
      但"最近 6 个月赚钱"不代表未来有效

运行: python strategy.py
(优先读取 ../../data_cache 的缓存;不存在时自动从 data.binance.vision 下载)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XAGUSDT", "XRPUSDT", "XAUUSDT", "RIVERUSDT", "DOGEUSDT", "BNBUSDT", "ZECUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "ADAUSDT", "BCHUSDT", "LINKUSDT", "PUMPUSDT", "AVAXUSDT", "LTCUSDT", "ENSOUSDT", "ENAUSDT", "FILUSDT", "WLFIUSDT", "TAOUSDT", "UNIUSDT", "WLDUSDT", "AAVEUSDT", "FARTCOINUSDT", "DOTUSDT", "NEARUSDT", "TRUMPUSDT", "ARBUSDT", "PENGUUSDT", "XPLUSDT", "ICPUSDT", "ACUUSDT", "LITUSDT", "CRVUSDT", "1000SHIBUSDT", "TRXUSDT"]

PARAMS = {"slow_h": 336, "fast_h": 72, "top_k": 40, "rebalance_h": 24}

FEE = 0.00012          # 单边手续费(maker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-12 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-21 00:00"
BT_END = "2026-08-19 23:00"


def signal_trend_pullback(prices, funding, p):
    """趋势回调:价格在 slow_h 均线上方(上升趋势)且跌破 fast_h 均线(短线回调)时
    买入,收复 fast_h 均线(反弹)或跌破 slow_h 均线(趋势破位)时离场;
    只交易流动性前 top_k 的币,等权分配,gross 归一到 1。"""
    px = prices.iloc[:, : p["top_k"]]
    slow = px.rolling(p["slow_h"]).mean()
    fast = px.rolling(p["fast_h"]).mean()
    sig = ((px > slow) & (px < fast)).astype(float)
    sig[slow.isna()] = 0.0
    sig = sig.iloc[::p["rebalance_h"]].reindex(px.index).ffill().fillna(0.0)
    gross = sig.abs().sum(axis=1)
    w = sig.div(gross.where(gross > 0, 1.0), axis=0)
    return w.reindex(columns=prices.columns).fillna(0.0)


def main():
    # 缓存查找顺序: T7 → 仓库根目录 data_cache → 本策略文件夹内(自动下载)
    for cand in (Path("/Volumes/T7/Obentech/strategy_factory_cache"),
                 HERE.parent.parent / "data_cache", HERE / "data_cache"):
        cache = cand
        if (cache / "klines").exists():
            break
    print(f"数据缓存: {cache}")
    prices, funding = engine.load_data(
        UNIVERSE, pd.Timestamp(DATA_START, tz="utc"),
        pd.Timestamp(BT_END, tz="utc"), cache)
    weights = signal_trend_pullback(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "趋势回调策略 (trend_pullback)")
    engine.plot_equity(res, HERE / "equity.png", "趋势回调策略 (trend_pullback) · 净值与回撤", "扣费后(maker 0.012% + 滑点 0.01%) · BN/OKX 永续 40 币")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
