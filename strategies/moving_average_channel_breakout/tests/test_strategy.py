from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.moving_average_channel_breakout as package
from strategies.moving_average_channel_breakout.strategy import crossover_signals
from strategies.moving_average_channel_breakout.strategy import MovingAverageChannelBreakout
from strategies.moving_average_channel_breakout.strategy import MovingAverageChannelBreakoutConfig
from strategies.moving_average_channel_breakout.strategy import risk_exit_triggered


class MovingAverageChannelBreakoutTests(unittest.TestCase):
    def test_config_uses_representable_fmz_defaults(self):
        config = MovingAverageChannelBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.fast_period, 7)
        self.assertEqual(config.slow_period, 14)
        self.assertTrue(config.stop_loss_and_take_profit)
        self.assertTrue(config.trail_stop)
        self.assertEqual(config.buy_stop_loss, 0.2)
        self.assertEqual(config.sell_stop_loss, 0.1)
        self.assertEqual(config.buy_take_profit, 0.4)
        self.assertEqual(config.sell_take_profit, 0.2)
        self.assertEqual(config.trail_stop_long, 1.1)
        self.assertEqual(config.trail_stop_short, 0.9)
        self.assertEqual(config.trail_stop_long_offset, 0.05)
        self.assertEqual(config.trail_stop_short_offset, 0.05)

    def test_crosses_preserve_source_direction(self):
        self.assertEqual(crossover_signals(9.0, 10.0, 11.0, 10.0), (True, False))
        self.assertEqual(crossover_signals(11.0, 10.0, 9.0, 10.0), (False, True))
        self.assertEqual(crossover_signals(10.0, 10.0, 10.0, 10.0), (False, False))
        self.assertEqual(crossover_signals(None, None, 11.0, 10.0), (False, False))

    def test_fixed_long_and_short_exits_use_source_percentages(self):
        common = self._risk_defaults()
        long_exit, _ = risk_exit_triggered(
            is_long=True,
            entry_price=100.0,
            price_increment=0.1,
            high=141.0,
            low=100.0,
            previous_extreme=100.0,
            **common,
        )
        short_exit, _ = risk_exit_triggered(
            is_long=False,
            entry_price=100.0,
            price_increment=0.1,
            high=100.0,
            low=79.0,
            previous_extreme=100.0,
            **common,
        )

        self.assertTrue(long_exit)
        self.assertTrue(short_exit)

    def test_trailing_exits_activate_at_source_thresholds(self):
        common = self._risk_defaults()
        common["stop_loss_and_take_profit"] = False
        long_exit, long_peak = risk_exit_triggered(
            is_long=True,
            entry_price=100.0,
            price_increment=0.1,
            high=112.0,
            low=112.0,
            previous_extreme=108.0,
            **common,
        )
        short_exit, short_trough = risk_exit_triggered(
            is_long=False,
            entry_price=100.0,
            price_increment=0.1,
            high=95.0,
            low=88.0,
            previous_extreme=92.0,
            **common,
        )

        self.assertTrue(long_exit)
        self.assertEqual(long_peak, 112.0)
        self.assertTrue(short_exit)
        self.assertEqual(short_trough, 88.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])

        config = MovingAverageChannelBreakoutConfig(**values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(MovingAverageChannelBreakout(config), MovingAverageChannelBreakout)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [MovingAverageChannelBreakoutConfig])
        self.assertEqual(strategies, [MovingAverageChannelBreakout])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("moving_average_channel_breakout", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, MovingAverageChannelBreakout)
        self.assertIs(descriptor.config_cls, MovingAverageChannelBreakoutConfig)

    @staticmethod
    def _risk_defaults() -> dict[str, bool | float]:
        return {
            "stop_loss_and_take_profit": True,
            "trail_stop": True,
            "buy_stop_loss": 0.2,
            "sell_stop_loss": 0.1,
            "buy_take_profit": 0.4,
            "sell_take_profit": 0.2,
            "trail_stop_long": 1.1,
            "trail_stop_short": 0.9,
            "trail_stop_long_offset": 0.05,
            "trail_stop_short_offset": 0.05,
        }


if __name__ == "__main__":
    unittest.main()
