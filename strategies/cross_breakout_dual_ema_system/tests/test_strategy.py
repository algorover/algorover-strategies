import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.cross_breakout_dual_ema_system import (
    CrossBreakoutDualEmaSystem,
    CrossBreakoutDualEmaSystemConfig,
)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = CrossBreakoutDualEmaSystemConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=32,
        )
        strategy = CrossBreakoutDualEmaSystem(config)
        self.assertEqual(strategy.config.ema_period, 32)
        self.assertEqual(strategy.config.warmup_days, 2)

    def test_long_setup_breakout_confirmation_and_exit(self) -> None:
        strategy = self._strategy()
        evaluate = strategy._evaluate_bar

        evaluate(open_=105, high=107, low=104, close=106, ema_high=100, ema_low=98)
        evaluate(open_=100, high=101, low=97, close=99, ema_high=100, ema_low=98)
        evaluate(open_=100, high=102, low=99, close=101, ema_high=100, ema_low=98)
        setup = evaluate(open_=102, high=105, low=101, close=104, ema_high=100, ema_low=98)
        breakout = evaluate(open_=104, high=106, low=102, close=103, ema_high=100, ema_low=98)
        entry = evaluate(open_=103, high=107, low=102, close=106, ema_high=100, ema_low=98)
        exit_ = evaluate(open_=99, high=100, low=96, close=97, ema_high=100, ema_low=98)

        self.assertFalse(setup.enter_long)
        self.assertFalse(breakout.enter_long)
        self.assertTrue(entry.enter_long)
        self.assertTrue(exit_.exit_long)

    def test_short_setup_breakout_confirmation_and_exit(self) -> None:
        strategy = self._strategy()
        evaluate = strategy._evaluate_bar

        evaluate(open_=95, high=96, low=93, close=94, ema_high=102, ema_low=100)
        evaluate(open_=99, high=102, low=98, close=101, ema_high=102, ema_low=100)
        evaluate(open_=100, high=101, low=98, close=99, ema_high=102, ema_low=100)
        evaluate(open_=98, high=99, low=95, close=96, ema_high=102, ema_low=100)
        evaluate(open_=96, high=98, low=94, close=97, ema_high=102, ema_low=100)
        entry = evaluate(open_=97, high=98, low=93, close=95, ema_high=102, ema_low=100)
        exit_ = evaluate(open_=101, high=104, low=100, close=103, ema_high=102, ema_low=100)

        self.assertTrue(entry.enter_short)
        self.assertTrue(exit_.exit_short)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        instrument = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = CrossBreakoutDualEmaSystemConfig(
            instrument_id=instrument,
            bar_type=bar_type,
            ema_period=strategy_data["ema_period"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertIsInstance(CrossBreakoutDualEmaSystem(config), CrossBreakoutDualEmaSystem)
        self.assertTrue(strategy_data["bar_type"].startswith(f"{strategy_data['instrument_id']}-"))
        self.assertEqual(
            preset["backtest"]["markets"][0]["instrument_id"],
            strategy_data["instrument_id"],
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("cross_breakout_dual_ema_system", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, CrossBreakoutDualEmaSystem)
        self.assertIs(descriptor.config_cls, CrossBreakoutDualEmaSystemConfig)

    @staticmethod
    def _strategy() -> CrossBreakoutDualEmaSystem:
        config = CrossBreakoutDualEmaSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        return CrossBreakoutDualEmaSystem(config)


if __name__ == "__main__":
    unittest.main()
