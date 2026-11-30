import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.candle_absorption import CandleAbsorption, CandleAbsorptionConfig
from strategies.candle_absorption.strategy import absorption_signal


class CandleAbsorptionTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CandleAbsorptionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            order_fraction=1.0,
            warmup_days=2,
        )
        strategy = CandleAbsorption(config)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.warmup_days, 2)
        self.assertEqual(len(strategy._bars), 0)

    def test_bullish_absorption_signal(self):
        signal = absorption_signal(older_volume=120, previous_open=10, previous_close=8,
                                   previous_volume=100, current_open=7, current_close=11,
                                   current_volume=80)
        self.assertEqual(signal, OrderSide.BUY)

    def test_bearish_absorption_signal(self):
        signal = absorption_signal(older_volume=120, previous_open=8, previous_close=10,
                                   previous_volume=100, current_open=11, current_close=7,
                                   current_volume=80)
        self.assertEqual(signal, OrderSide.SELL)

    def test_signal_requires_strict_body_and_volume_relations(self):
        equal_body = absorption_signal(120, 10, 8, 100, 7, 9, 80)
        equal_previous_volume = absorption_signal(120, 10, 8, 80, 7, 11, 80)
        equal_older_volume = absorption_signal(80, 10, 8, 100, 7, 11, 80)
        same_direction = absorption_signal(120, 8, 10, 100, 7, 11, 80)
        self.assertIsNone(equal_body)
        self.assertIsNone(equal_previous_volume)
        self.assertIsNone(equal_older_volume)
        self.assertIsNone(same_direction)

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = CandleAbsorptionConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.order_fraction, 0)
        self.assertLessEqual(config.order_fraction, 1)
        self.assertGreaterEqual(config.warmup_days, 2)

    def test_local_discovery(self):
        descriptor = resolve_strategy("candle_absorption", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, CandleAbsorption)
        self.assertIs(descriptor.config_cls, CandleAbsorptionConfig)


if __name__ == "__main__":
    unittest.main()
