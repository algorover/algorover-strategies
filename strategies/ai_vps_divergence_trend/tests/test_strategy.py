from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ai_vps_divergence_trend.strategy import AiVpsDivergenceTrendConfig
from strategies.ai_vps_divergence_trend.strategy import TrueRangeAverages
from strategies.ai_vps_divergence_trend.strategy import WowTrend
from strategies.ai_vps_divergence_trend.strategy import divergence_signals
from strategies.ai_vps_divergence_trend.strategy import entry_decision
from strategies.ai_vps_divergence_trend.strategy import profit_target_reached


class SourceSignalTest(unittest.TestCase):
    def test_default_config_preserves_source_numeric_inputs(self) -> None:
        config = AiVpsDivergenceTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.vps_length, 11)
        self.assertEqual(config.vps_overbought, 78.0)
        self.assertEqual(config.vps_oversold, 27.0)
        self.assertEqual(config.capital_per_trade, 1000.0)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.atr_multiplier, 1.7)
        self.assertEqual(config.buy_profit_target, 1500.0)
        self.assertEqual(config.sell_profit_target, 1000.0)

    def test_divergence_matches_two_confirmed_prior_bars(self) -> None:
        bullish, bearish = divergence_signals(
            lows=(10.0, 9.0, 8.0),
            highs=(12.0, 13.0, 14.0),
            rsi_values=(30.0, 35.0, 40.0),
        )
        self.assertTrue(bullish)
        self.assertFalse(bearish)
        bullish, bearish = divergence_signals(
            lows=(8.0, 9.0, 10.0),
            highs=(12.0, 14.0, 15.0),
            rsi_values=(70.0, 65.0, 60.0),
        )
        self.assertFalse(bullish)
        self.assertTrue(bearish)

    def test_entry_statement_order_allows_combined_buy_to_override_sell(self) -> None:
        self.assertEqual(
            entry_decision(
                rsi=80.0,
                overbought=78.0,
                oversold=27.0,
                bullish_divergence=False,
                bearish_divergence=False,
                combined_buy=True,
                combined_sell=False,
            ),
            (1, "BUY"),
        )

    def test_profit_targets_are_asymmetric_and_close_based(self) -> None:
        self.assertTrue(
            profit_target_reached(
                side=1,
                close=1600.0,
                average_price=100.0,
                position_size=1.0,
                buy_target=1500.0,
                sell_target=1000.0,
            ),
        )
        self.assertTrue(
            profit_target_reached(
                side=-1,
                close=100.0,
                average_price=1100.0,
                position_size=1.0,
                buy_target=1500.0,
                sell_target=1000.0,
            ),
        )


class SourceIndicatorTest(unittest.TestCase):
    def test_true_range_seeds_both_source_average_methods(self) -> None:
        averages = TrueRangeAverages(atr_period=2, volatility_period=3)
        averages.update(11.0, 9.0, 10.0)
        averages.update(13.0, 10.0, 12.0)
        self.assertEqual(averages.atr_sma, 2.5)
        self.assertEqual(averages.wilder_value, 2.5)
        averages.update(14.0, 11.0, 13.0)
        self.assertEqual(averages.wilder_value, 2.75)
        self.assertEqual(averages.volatility_sma, 8.0 / 3.0)

    def test_wow_trend_switches_on_previous_channel_breaks(self) -> None:
        trend = WowTrend(multiplier=1.0)
        trend.update(source=10.0, close=10.0, atr=1.0)
        trend.update(source=8.0, close=8.0, atr=1.0)
        self.assertEqual((trend.previous_trend, trend.trend), (1, -1))
        trend.update(source=12.0, close=12.0, atr=1.0)
        self.assertEqual((trend.previous_trend, trend.trend), (-1, 1))


class RecommendedPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AiVpsDivergenceTrendConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id.value, market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.vps_oversold, config.vps_overbought)
        self.assertGreaterEqual(config.warmup_days * 24, 20)


if __name__ == "__main__":
    unittest.main()
