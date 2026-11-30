import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cross_atr_stop import EmaCrossAtrStop
from strategies.ema_cross_atr_stop import EmaCrossAtrStopConfig


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = EmaCrossAtrStopConfig(
            instrument_id=InstrumentId.from_str("TRBUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("TRBUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=9,
            slow_ema_period=21,
            atr_period=14,
            atr_multiplier=1.5,
            warmup_days=30,
        )
        strategy = EmaCrossAtrStop(config)
        self.assertEqual(strategy.config.fast_ema_period, 9)
        self.assertEqual(strategy.config.slow_ema_period, 21)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EmaCrossAtrStopConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ema_period=strategy_data["fast_ema_period"],
            slow_ema_period=strategy_data["slow_ema_period"],
            atr_period=strategy_data["atr_period"],
            atr_multiplier=strategy_data["atr_multiplier"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_cross_signal_preserves_direction(self):
        self.assertEqual(EmaCrossAtrStop.cross_signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(EmaCrossAtrStop.cross_signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(EmaCrossAtrStop.cross_signal(99.0, 100.0, 99.5, 100.0), 0)

    def test_stop_price_preserves_long_and_short_formulas(self):
        self.assertEqual(EmaCrossAtrStop.stop_price(100.0, 4.0, 1.5, is_long=True), 94.0)
        self.assertEqual(EmaCrossAtrStop.stop_price(100.0, 4.0, 1.5, is_long=False), 106.0)

    def test_invalid_ema_order_is_rejected(self):
        config = EmaCrossAtrStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=21,
            slow_ema_period=9,
        )
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            EmaCrossAtrStop(config)


if __name__ == "__main__":
    unittest.main()
