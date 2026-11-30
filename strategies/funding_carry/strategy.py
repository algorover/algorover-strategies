# -*- coding: utf-8 -*-
"""资金费率 carry策略 (funding_carry)

市场中性 carry 策略:按近 336h 平均资金费率排序,做空费率最高的 5 个币、做多费率最低(或为负)的 5 个币,两边都收资金费,每 24h 调仓。收益主要来自资金费,价格敞口中性。挂单调仓,按 maker 费率计。

生成日期: 2026-08-16(策略工厂自动生成,仅用于研究/展示,非实盘建议)
回测区间: 2026-02-17 00:00 ~ 2026-08-15 23:00(UTC,最近 180 天)
币池: BN ∩ OKX 高流动性 USDT 永续 40 币
      (按回测窗口开始前 40 天的 Binance 成交额定池,避免选币前视偏差;快照见 UNIVERSE)

回测统计(扣费后):
    总收益 +33.73% | 年化 +80.29% | Sharpe 1.96 | 最大回撤 17.68%
    前半段 +15.32% / 后半段 +15.97% | 日均换手 14.3% | 费用拖累 0.57%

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

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAGUSDT", "XAUUSDT", "RIVERUSDT", "ZECUSDT", "DOGEUSDT", "BNBUSDT", "HYPEUSDT", "1000PEPEUSDT", "SUIUSDT", "PIPPINUSDT", "ADAUSDT", "BCHUSDT", "LINKUSDT", "PUMPUSDT", "ASTERUSDT", "LTCUSDT", "AVAXUSDT", "ENAUSDT", "FILUSDT", "TAOUSDT", "UNIUSDT", "WLDUSDT", "WLFIUSDT", "AAVEUSDT", "DOTUSDT", "NEARUSDT", "PENGUUSDT", "XPLUSDT", "TRUMPUSDT", "LITUSDT", "ARBUSDT", "ICPUSDT", "1000BONKUSDT", "1000SHIBUSDT", "CRVUSDT", "TRXUSDT"]

PARAMS = {"fr_lookback_h": 336, "n_side": 5, "rebalance_h": 24}

FEE = 0.00012          # 单边手续费(maker)
SLIPPAGE = 0.0001    # 单边滑点假设
DATA_START = "2026-01-08 00:00"   # 含信号 lookback 缓冲
BT_START = "2026-02-17 00:00"
BT_END = "2026-08-15 23:00"


def signal_funding_carry(prices, funding, p):
    """资金费率 carry:按近 fr_lookback_h 小时平均资金费率排序,
    做空高费率币(收资金费)、做多低/负费率币(负费率时同样收费),市场中性。"""
    look, n = p["fr_lookback_h"], p["n_side"]
    ev = funding.where(funding != 0.0)
    fr = ev.rolling(look, min_periods=3).mean()
    score = -fr.ffill()                      # 费率越高越该做空 → 分数越低
    reb_hours = prices.index[look::p["rebalance_h"]]
    rows = {}
    for t in reb_hours:
        s = score.loc[t].dropna()
        if len(s) < 2 * n:
            continue
        w = pd.Series(0.0, index=prices.columns)
        w[s.nlargest(n).index] = 0.5 / n     # 分数高 = 费率低/负 → 做多
        w[s.nsmallest(n).index] = -0.5 / n   # 分数低 = 费率高 → 做空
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
    weights = signal_funding_carry(prices, funding, PARAMS)
    res = engine.backtest(prices, weights, funding,
                          fee=FEE, slippage=SLIPPAGE, start=BT_START, end=BT_END)
    engine.print_stats(res, "资金费率 carry策略 (funding_carry)")
    engine.plot_equity(res, HERE / "equity.png", "资金费率 carry策略 (funding_carry) · 净值与回撤", "扣费后(maker 0.012% + 滑点 0.01%) · BN/OKX 永续 40 币")
    print(f"净值图已保存: {HERE / 'equity.png'}")


if __name__ == "__main__":
    main()
