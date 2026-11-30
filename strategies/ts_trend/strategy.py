# -*- coding: utf-8 -*-
"""时序趋势策略 (ts_trend)

时序趋势策略:对流动性前 40 的币计算 120h/720h 均线,快线上穿做多、否则空仓,等权分配,每 8h 检查一次。趋势信号顺势成交,按 taker 费率计。

生成日期: 2026-08-11(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-12 00:00 ~ 2026-08-10 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +30.90% | 年化 +72.63% | Sharpe 1.15 | 最大回撤 24.57%
    前半段 +18.00% / 后半段 +10.93% | 日均换手 26.6% | 费用拖累 1.91%

费率与假设:
    - 吃单(taker)成交,单边费率 0.0300%,另加 0.01% 滑点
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

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAGUSDT", "RIVERUSDT", "XAUUSDT", "DOGEUSDT", "ZECUSDT", "BNBUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "ADAUSDT", "BCHUSDT", "PIPPINUSDT", "LINKUSDT", "PUMPUSDT", "ASTERUSDT", "AVAXUSDT", "LTCUSDT", "ENAUSDT", "FILUSDT", "UNIUSDT", "WLDUSDT", "TAOUSDT", "1000BONKUSDT", "WLFIUSDT", "AAVEUSDT", "DOTUSDT", "NEARUSDT", "PENGUUSDT", "TRUMPUSDT", "LITUSDT", "XPLUSDT", "1000SHIBUSDT", "ARBUSDT", "ICPUSDT", "CRVUSDT", "TRXUSDT"]

PARAMS = {"mode": "long_flat", "top_k": 40, "rebalance_h": 8, "fast_h": 120, "slow_h": 720}

FEE = 0.0003          # 单边手续费(taker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-03 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-12 00:00"
BT_END = "2026-08-10 23:00"


def signal_ts_trend(prices, funding, p):
    """时序趋势:fast/slow 均线,fast>slow 做多(long_short 模式下反向做空),
    只交易流动性前 top_k 的币,等权分配,gross 归一到 1。"""
    px = prices.iloc[:, : p["top_k"]]
    fast = px.rolling(p["fast_h"]).mean()
    slow = px.rolling(p["slow_h"]).mean()
    sig = (fast > slow).astype(float)
    if p["mode"] == "long_short":
        sig = sig * 2.0 - 1.0
    sig[slow.isna()] = 0.0
    # 每 rebalance_h 小时才更新一次,减少归一化漂移带来的碎股换手
    sig = sig.iloc[::p["rebalance_h"]].reindex(px.index).ffill().fillna(0.0)
    gross = sig.abs().sum(axis=1)
    w = sig.div(gross.where(gross > 0, 1.0), axis=0)
    return w.reindex(columns=prices.columns).fillna(0.0)


def main():
    cache = HERE.parent.parent / "data_cache"
    if not (cache / "klines").exists():
        cache = HERE / "data_cache"
    print(f"数据缓存: {cache}")
    prices, funding = engine.load_data(
        UNIVERSE, pd.Timestamp(DATA_START, tz="utc"),
        pd.Timestamp(BT_END, tz="utc"), cache)
    weights = signal_ts_trend(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "时序趋势策略 (ts_trend)")
    engine.plot_equity(res, HERE / "equity.png", "时序趋势策略 (ts_trend) · 近180天净值", "扣费后(taker 0.030% + 滑点 0.01%) · BN/OKX 永续 40 币 · 2026-02-12 ~ 2026-08-10")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
