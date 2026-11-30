import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_golden_cross_breakout import DualEmaGoldenCrossBreakout
from strategies.dual_ema_golden_cross_breakout import DualEmaGoldenCrossBreakoutConfig
from strategies.dual_ema_golden_cross_breakout.strategy import source_signal
from strategies.dual_ema_golden_cross_breakout.strategy import take_profit_reached


class DualEmaGoldenCrossBreakoutTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualEmaGoldenCrossBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            short_ema_period=26,
            long_ema_period=200,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            order_quantity=1.0,
            warmup_days=10,
        )
        strategy = DualEmaGoldenCrossBreakout(config)
        self.assertEqual(strategy.config.short_ema_period, 26)
        self.assertEqual(strategy.config.long_ema_period, 200)
        self.assertEqual(strategy.config.take_profit_pct, 2.0)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)
        self.assertEqual(strategy.config.order_quantity, 1.0)

    def test_source_signal_preserves_entries_and_direction(self):
        self.assertEqual(source_signal(99.0, 102.0, 98.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(source_signal(99.0, 101.0, 101.0, 100.0, 101.5, 100.5), 1)
        self.assertEqual(source_signal(101.0, 98.0, 102.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(source_signal(101.0, 99.0, 99.0, 100.0, 99.5, 100.0), 0)

    def test_take_profit_uses_close_and_position_side(self):
        self.assertTrue(take_profit_reached(1, 102.0, 100.0, 2.0))
        self.assertFalse(take_profit_reached(1, 101.99, 100.0, 2.0))
        self.assertTrue(take_profit_reached(-1, 98.0, 100.0, 2.0))
        self.assertFalse(take_profit_reached(-1, 98.01, 100.0, 2.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = preset["strategy"]
        config = DualEmaGoldenCrossBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            short_ema_period=strategy_config["short_ema_period"],
            long_ema_period=strategy_config["long_ema_period"],
            take_profit_pct=strategy_config["take_profit_pct"],
            stop_loss_pct=strategy_config["stop_loss_pct"],
            order_quantity=strategy_config["order_quantity"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertLess(config.short_ema_period, config.long_ema_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("dual_ema_golden_cross_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
