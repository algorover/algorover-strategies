import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_atr_dynamic_stop_loss import MacdAtrDynamicStopLoss
from strategies.macd_atr_dynamic_stop_loss import MacdAtrDynamicStopLossConfig
from strategies.macd_atr_dynamic_stop_loss.strategy import initial_stop_levels
from strategies.macd_atr_dynamic_stop_loss.strategy import macd_cross_signals
from strategies.macd_atr_dynamic_stop_loss.strategy import ratchet_trailing_stop


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MacdAtrDynamicStopLossConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_smoothing=9,
            atr_length=14,
            stop_loss_multiplier=1.0,
            use_trailing_stop=True,
            trail_atr_multiplier=2.0,
            ema_length=20,
            warmup_days=4,
        )
        strategy = MacdAtrDynamicStopLoss(config)
        self.assertEqual(strategy.config.macd_fast_length, 12)
        self.assertEqual(strategy.config.macd_slow_length, 26)
        self.assertEqual(strategy.config.macd_signal_smoothing, 9)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.stop_loss_multiplier, 1.0)
        self.assertTrue(strategy.config.use_trailing_stop)
        self.assertEqual(strategy.config.trail_atr_multiplier, 2.0)
        self.assertEqual(strategy.config.ema_length, 20)

    def test_macd_cross_direction_and_ema_filter(self):
        self.assertEqual(macd_cross_signals(-0.1, 0.2, 101.0, 100.0), (True, False))
        self.assertEqual(macd_cross_signals(-0.1, 0.2, 99.0, 100.0), (False, False))
        self.assertEqual(macd_cross_signals(0.1, -0.2, 99.0, 100.0), (False, True))
        self.assertEqual(macd_cross_signals(None, 0.2, 101.0, 100.0), (False, False))

    def test_stop_initialization_and_upward_only_ratchet(self):
        fixed, trailing = initial_stop_levels(100.0, 5.0, 1.0, 2.0)
        self.assertEqual((fixed, trailing), (95.0, 90.0))
        self.assertEqual(ratchet_trailing_stop(trailing, 110.0, 5.0, 2.0), 100.0)
        self.assertEqual(ratchet_trailing_stop(100.0, 90.0, 5.0, 2.0), 100.0)

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MacdAtrDynamicStopLossConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertEqual(str(config.bar_type.instrument_id), str(config.instrument_id))
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "macd_atr_dynamic_stop_loss",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MacdAtrDynamicStopLossConfig)
        self.assertIs(descriptor.strategy_cls, MacdAtrDynamicStopLoss)


if __name__ == "__main__":
    unittest.main()
