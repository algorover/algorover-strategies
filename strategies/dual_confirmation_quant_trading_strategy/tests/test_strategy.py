import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_confirmation_quant_trading_strategy import DualConfirmationQuantTradingConfig
from strategies.dual_confirmation_quant_trading_strategy import DualConfirmationQuantTradingStrategy
from strategies.dual_confirmation_quant_trading_strategy.strategy import combined_position
from strategies.dual_confirmation_quant_trading_strategy.strategy import pvo_position
from strategies.dual_confirmation_quant_trading_strategy.strategy import reversal_position


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualConfirmationQuantTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50,
            pvo_short_ema=12,
            pvo_long_ema=26,
            pvo_signal_ema=9,
            reverse=False,
            warmup_days=1,
        )
        strategy = DualConfirmationQuantTradingStrategy(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.pvo_long_ema, 26)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_signal_direction_and_state(self):
        self.assertEqual(
            reversal_position(
                close_two_bars_ago=98.0,
                previous_close=99.0,
                close=100.0,
                fast=60.0,
                slow=70.0,
                level=50.0,
                previous_position=0,
            ),
            1,
        )
        self.assertEqual(
            reversal_position(
                close_two_bars_ago=102.0,
                previous_close=101.0,
                close=100.0,
                fast=40.0,
                slow=30.0,
                level=50.0,
                previous_position=1,
            ),
            -1,
        )
        self.assertEqual(
            reversal_position(
                close_two_bars_ago=100.0,
                previous_close=100.0,
                close=100.0,
                fast=50.0,
                slow=50.0,
                level=50.0,
                previous_position=-1,
            ),
            -1,
        )

    def test_pvo_direction_and_dual_confirmation(self):
        self.assertEqual(pvo_position(pvo=2.0, signal=1.0, previous_position=0), -1)
        self.assertEqual(pvo_position(pvo=-2.0, signal=-1.0, previous_position=0), 1)
        self.assertEqual(pvo_position(pvo=1.0, signal=1.0, previous_position=-1), -1)
        self.assertEqual(combined_position(1, 1), 1)
        self.assertEqual(combined_position(-1, -1), -1)
        self.assertEqual(combined_position(1, -1), 0)
        self.assertEqual(combined_position(1, 1, reverse=True), -1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DualConfirmationQuantTradingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
