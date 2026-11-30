# -*- coding: utf-8 -*-
"""截面动量策略 (xs_momentum)

市场中性截面策略:按过去 504h 收益率(跳过最近 24h)对全池排序,做多强者/做空弱者——做多收益最高的 3 个币、做空最低的 3 个币,每 48h 调仓,多空各占 50% 仓位。挂单调仓,按 maker 费率计。

生成日期: 2026-08-11(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-12 00:00 ~ 2026-08-10 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +80.01% | 年化 +229.37% | Sharpe 2.46 | 最大回撤 29.56%
    前半段 +29.52% / 后半段 +38.99% | 日均换手 25.0% | 费用拖累 0.99%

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

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAGUSDT", "RIVERUSDT", "XAUUSDT", "DOGEUSDT", "ZECUSDT", "BNBUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "ADAUSDT", "BCHUSDT", "PIPPINUSDT", "LINKUSDT", "PUMPUSDT", "ASTERUSDT", "AVAXUSDT", "LTCUSDT", "ENAUSDT", "FILUSDT", "UNIUSDT", "WLDUSDT", "TAOUSDT", "1000BONKUSDT", "WLFIUSDT", "AAVEUSDT", "DOTUSDT", "NEARUSDT", "PENGUUSDT", "TRUMPUSDT", "LITUSDT", "XPLUSDT", "1000SHIBUSDT", "ARBUSDT", "ICPUSDT", "CRVUSDT", "TRXUSDT"]

PARAMS = {"lookback_h": 504, "skip_h": 24, "n_side": 3, "rebalance_h": 48, "direction": "momentum"}

FEE = 0.00012          # 单边手续费(maker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-03 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-12 00:00"
BT_END = "2026-08-10 23:00"


def signal_xs_momentum(prices, funding, p):
    """截面动量/反转:按过去 lookback_h 小时收益(跳过最近 skip_h)排序,
    做多头部 n_side 个、做空尾部 n_side 个,市场中性,每 rebalance_h 小时调仓。"""
    look, skip, n = p["lookback_h"], p["skip_h"], p["n_side"]
    score = prices.shift(skip).pct_change(look)
    if p["direction"] == "reversal":
        score = -score
    reb_hours = prices.index[look + skip::p["rebalance_h"]]
    rows = {}
    for t in reb_hours:
        s = score.loc[t].dropna()
        if len(s) < 2 * n:
            continue
        w = pd.Series(0.0, index=prices.columns)
        w[s.nlargest(n).index] = 0.5 / n
        w[s.nsmallest(n).index] = -0.5 / n
        rows[t] = w
    if not rows:
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    return pd.DataFrame(rows).T.reindex(prices.index).ffill().fillna(0.0)


def main():
    cache = HERE.parent.parent / "data_cache"
    if not (cache / "klines").exists():
        cache = HERE / "data_cache"
    print(f"数据缓存: {cache}")
    prices, funding = engine.load_data(
        UNIVERSE, pd.Timestamp(DATA_START, tz="utc"),
        pd.Timestamp(BT_END, tz="utc"), cache)
    weights = signal_xs_momentum(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "截面动量策略 (xs_momentum)")
    engine.plot_equity(res, HERE / "equity.png", "截面动量策略 (xs_momentum) · 近180天净值", "扣费后(maker 0.012% + 滑点 0.01%) · BN/OKX 永续 40 币 · 2026-02-12 ~ 2026-08-10")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
