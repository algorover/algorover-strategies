from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss as strategy_package
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig,
)
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    _PineAtr,
)
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    _PineEma,
)
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    atr_stop_price,
)
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    long_entry_signal,
)
from strategies.macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss.strategy import (
    take_profit_levels,
)


class SourceSemanticsTest(unittest.TestCase):
    def test_long_entry_requires_macd_cross_and_current_uptrend(self) -> None:
        self.assertTrue(
            long_entry_signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.25,
                signal=0.1,
                ema=101.0,
                sma=100.0,
            )
        )
        self.assertFalse(
            long_entry_signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.25,
                signal=0.1,
                ema=99.0,
                sma=100.0,
            )
        )

    def test_source_exit_levels_preserve_percentages_and_atr_formula(self) -> None:
        self.assertEqual(take_profit_levels(100.0, 1.0, 5.0), (101.0, 105.0))
        self.assertAlmostEqual(atr_stop_price(100.0, 4.0, 2.2), 91.2)

    def test_recursive_indicators_seed_from_first_source_bar(self) -> None:
        ema = _PineEma(3)
        ema.update_raw(10.0)
        ema.update_raw(14.0)
        self.assertEqual(ema.value, 12.0)

        atr = _PineAtr(2)
        atr.update_raw(12.0, 10.0, 11.0)
        atr.update_raw(15.0, 11.0, 14.0)
        self.assertEqual(atr.value, 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ribbon_period=34,
            fast_length=3,
            slow_length=5,
            signal_smoothing=2,
            simple_oscillator=False,
            simple_signal=True,
            take_profit_1_pct=1.0,
            take_profit_1_qty_pct=10.0,
            take_profit_2_pct=5.0,
            take_profit_2_qty_pct=50.0,
            stop_multiplier=2.2,
            atr_period=17,
        )
        self.assertEqual(config.ribbon_period, 34)
        self.assertEqual(config.stop_multiplier, 2.2)
        self.assertEqual(config.take_profit_2_qty_pct, 50.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.ribbon_period)
        self.assertLess(config.take_profit_1_qty_pct + config.take_profit_2_qty_pct, 100.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_moving_average_crossover_trend_following_strategy_with_trailing_stop_loss"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLoss",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLoss",
                "MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "macd-moving-average-crossover-trend-following-strategy-with-trailing-stop-loss",
        )


if __name__ == "__main__":
    unittest.main()
