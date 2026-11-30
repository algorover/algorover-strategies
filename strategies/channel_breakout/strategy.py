# -*- coding: utf-8 -*-
"""通道突破策略 (channel_breakout)

通道突破策略:对流动性前 40 的币,收盘价升破前 504h 最高价做多,跌破前 168h 最低价平仓,持仓等权分配,每 8h 检查一次。突破信号顺势成交,按 taker 费率计。

生成日期: 2026-08-15(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-16 00:00 ~ 2026-08-14 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +56.62% | 年化 +148.38% | Sharpe 1.46 | 最大回撤 38.16%
    前半段 +7.49% / 后半段 +45.70% | 日均换手 37.6% | 费用拖累 2.70%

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

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAGUSDT", "RIVERUSDT", "XAUUSDT", "ZECUSDT", "DOGEUSDT", "BNBUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "ADAUSDT", "BCHUSDT", "LINKUSDT", "PUMPUSDT", "LTCUSDT", "AVAXUSDT", "ENAUSDT", "ENSOUSDT", "FILUSDT", "FARTCOINUSDT", "TAOUSDT", "UNIUSDT", "WLDUSDT", "WLFIUSDT", "AAVEUSDT", "DOTUSDT", "NEARUSDT", "ACUUSDT", "XPLUSDT", "PENGUUSDT", "LITUSDT", "TRUMPUSDT", "ARBUSDT", "ICPUSDT", "1000SHIBUSDT", "VIRTUALUSDT", "POLUSDT"]

PARAMS = {"entry_h": 504, "exit_h": 168, "mode": "long_flat", "top_k": 40, "rebalance_h": 8}

FEE = 0.0003          # 单边手续费(taker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-07 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-16 00:00"
BT_END = "2026-08-14 23:00"


def signal_channel_breakout(prices, funding, p):
    """通道突破:收盘价升破前 entry_h 小时最高价做多,跌破前 exit_h 小时最低价平仓
    (long_short 模式下跌破 entry_h 低点做空、升破 exit_h 高点平空),
    只交易流动性前 top_k 的币,等权分配,gross 归一到 1。"""
    px = prices.iloc[:, : p["top_k"]]
    hi_entry = px.shift(1).rolling(p["entry_h"]).max()
    lo_exit = px.shift(1).rolling(p["exit_h"]).min()
    pos = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    pos[px < lo_exit] = 0.0
    if p["mode"] == "long_short":
        lo_entry = px.shift(1).rolling(p["entry_h"]).min()
        hi_exit = px.shift(1).rolling(p["exit_h"]).max()
        pos[px > hi_exit] = 0.0
        pos[px < lo_entry] = -1.0
    pos[px > hi_entry] = 1.0
    pos = pos.ffill().fillna(0.0)
    pos = pos.iloc[::p["rebalance_h"]].reindex(px.index).ffill().fillna(0.0)
    gross = pos.abs().sum(axis=1)
    w = pos.div(gross.where(gross > 0, 1.0), axis=0)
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
    weights = signal_channel_breakout(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "通道突破策略 (channel_breakout)")
    engine.plot_equity(res, HERE / "equity.png", "通道突破策略 (channel_breakout) · 净值与回撤", "扣费后(taker 0.030% + 滑点 0.01%) · BN/OKX 永续 40 币")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
