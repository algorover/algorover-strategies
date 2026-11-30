# -*- coding: utf-8 -*-
"""动量轮动策略 (momentum_rotation)

动量轮动策略:每 24h 按过去 720h 收益率对流动性前 40 的币排序,等权做多动量最强的 5 个(单币仓位 1/5);只持有动量为正的币,不足时留现金、全负时空仓(绝对动量过滤)。多头轮动结构,无空头腿。挂单调仓,按 maker 费率计。

生成日期: 2026-08-17(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-18 00:00 ~ 2026-08-16 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +33.97% | 年化 +80.95% | Sharpe 1.14 | 最大回撤 28.69%
    前半段 +5.88% / 后半段 +26.53% | 日均换手 28.0% | 费用拖累 1.11%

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

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAGUSDT", "XAUUSDT", "RIVERUSDT", "DOGEUSDT", "ZECUSDT", "BNBUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "ADAUSDT", "BCHUSDT", "LINKUSDT", "PUMPUSDT", "LTCUSDT", "AVAXUSDT", "ENAUSDT", "ENSOUSDT", "FILUSDT", "TAOUSDT", "UNIUSDT", "WLDUSDT", "FARTCOINUSDT", "WLFIUSDT", "AAVEUSDT", "DOTUSDT", "NEARUSDT", "ACUUSDT", "TRUMPUSDT", "PENGUUSDT", "XPLUSDT", "LITUSDT", "ARBUSDT", "ICPUSDT", "POLUSDT", "CRVUSDT", "TRXUSDT"]

PARAMS = {"lookback_h": 720, "n_pick": 5, "top_k": 40, "rebalance_h": 24}

FEE = 0.00012          # 单边手续费(maker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-09 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-18 00:00"
BT_END = "2026-08-16 23:00"


def signal_momentum_rotation(prices, funding, p):
    """动量轮动:每 rebalance_h 小时按过去 lookback_h 收益率对流动性前 top_k 的币排序,
    等权做多动量最强的 n_pick 个;只持有动量为正的币,不足时留现金、
    全负时空仓(绝对动量过滤)。多头轮动结构,无空头腿。"""
    look, n = p["lookback_h"], p["n_pick"]
    px = prices.iloc[:, : p["top_k"]]
    mom = px.pct_change(look)
    reb_hours = px.index[look::p["rebalance_h"]]
    rows = {}
    for t in reb_hours:
        s = mom.loc[t].dropna()
        s = s[s > 0]
        w = pd.Series(0.0, index=prices.columns)
        if len(s) > 0:
            w[s.nlargest(min(n, len(s))).index] = 1.0 / n
        rows[t] = w
    if not rows:
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    return pd.DataFrame(rows).T.reindex(prices.index).ffill().fillna(0.0)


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
    weights = signal_momentum_rotation(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "动量轮动策略 (momentum_rotation)")
    engine.plot_equity(res, HERE / "equity.png", "动量轮动策略 (momentum_rotation) · 净值与回撤", "扣费后(maker 0.012% + 滑点 0.01%) · BN/OKX 永续 40 币")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
