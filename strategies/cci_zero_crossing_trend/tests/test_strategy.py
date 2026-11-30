from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_zero_crossing_trend as strategy_package
from strategies.cci_zero_crossing_trend.strategy import CciZeroCrossingTrend
from strategies.cci_zero_crossing_trend.strategy import CciZeroCrossingTrendConfig
from strategies.cci_zero_crossing_trend.strategy import crossed_above_zero
from strategies.cci_zero_crossing_trend.strategy import crossed_below_zero
from strategies.cci_zero_crossing_trend.strategy import pine_cci
from strategies.cci_zero_crossing_trend.strategy import source_entry_action
from strategies.cci_zero_crossing_trend.strategy import stop_is_active


class CciZeroCrossingTrendTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(pine_cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(pine_cci((2.0, 2.0, 2.0)), 0.0)

    def test_cross_helpers_preserve_strict_pine_boundaries(self) -> None:
        self.assertTrue(crossed_above_zero(0.0, 1.0))
        self.assertFalse(crossed_above_zero(1.0, 2.0))
        self.assertTrue(crossed_below_zero(0.0, -1.0))
        self.assertFalse(crossed_below_zero(-1.0, -2.0))

    def test_source_defaults_drive_zero_crossing_signals(self) -> None:
        config = CciZeroCrossingTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(config.cci_length, 20)
        self.assertEqual(config.long_stop_price, -100.0)
        self.assertEqual(config.short_stop_price, 100.0)
        self.assertEqual(source_entry_action(-0.1, 0.1), OrderSide.BUY)
        self.assertEqual(source_entry_action(0.1, -0.1), OrderSide.SELL)
        self.assertIsNone(source_entry_action(-1.0, -0.5))

    def test_source_stop_values_are_entry_triggers(self) -> None:
        self.assertTrue(stop_is_active(OrderSide.BUY, 50000.0, -100.0))
        self.assertFalse(stop_is_active(OrderSide.SELL, 50000.0, 100.0))
        self.assertTrue(stop_is_active(OrderSide.SELL, 50.0, 100.0))

    def test_invalid_stop_order_is_rejected(self) -> None:
        common = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        }
        with self.assertRaisesRegex(ValueError, "long_stop_price"):
            CciZeroCrossingTrend(
                CciZeroCrossingTrendConfig(
                    **common,
                    long_stop_price=100.0,
                    short_stop_price=100.0,
                ),
            )

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciZeroCrossingTrendConfig])
        self.assertEqual(strategies, [CciZeroCrossingTrend])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        values = default["strategy"]
        config = CciZeroCrossingTrendConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            cci_length=values["cci_length"],
            long_stop_price=values["long_stop_price"],
            short_stop_price=values["short_stop_price"],
            order_quantity=values["order_quantity"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(
            str(config.bar_type),
            f"{config.instrument_id}-1-DAY-LAST-EXTERNAL",
        )
        self.assertGreaterEqual(config.warmup_days, config.cci_length)


if __name__ == "__main__":
    unittest.main()
