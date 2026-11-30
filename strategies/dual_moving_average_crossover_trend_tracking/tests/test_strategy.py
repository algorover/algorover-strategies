import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_trend_tracking import (
    DualMovingAverageCrossoverTrendTracking,
    DualMovingAverageCrossoverTrendTrackingConfig,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=10,
            slow_period=20,
        )
        strategy = DualMovingAverageCrossoverTrendTracking(config)
        self.assertEqual(strategy.config.fast_period, 10)
        self.assertEqual(strategy.config.slow_period, 20)

    def test_cross_signal_preserves_long_and_short_direction(self) -> None:
        signal = DualMovingAverageCrossoverTrendTracking._cross_signal
        self.assertEqual(signal(9.0, 10.0, 11.0, 10.0), OrderSide.BUY)
        self.assertEqual(signal(11.0, 10.0, 9.0, 10.0), OrderSide.SELL)
        self.assertIsNone(signal(11.0, 10.0, 12.0, 10.0))

    def test_equal_previous_values_can_cross(self) -> None:
        signal = DualMovingAverageCrossoverTrendTracking._cross_signal
        self.assertEqual(signal(10.0, 10.0, 10.1, 10.0), OrderSide.BUY)
        self.assertEqual(signal(10.0, 10.0, 9.9, 10.0), OrderSide.SELL)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DualMovingAverageCrossoverTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(preset["backtest"]["days"], 90)


if __name__ == "__main__":
    unittest.main()
