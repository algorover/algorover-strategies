from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.backtest_engine import BacktestEngine
from strategies.backtest_engine import BacktestEngineConfig
from strategies.backtest_engine.strategy import crossover_direction
from strategies.backtest_engine.strategy import touched_exit


class BacktestEngineTests(unittest.TestCase):
    def test_crossover_direction_matches_pine_crosses(self) -> None:
        self.assertEqual(
            crossover_direction(previous_fast=99.0, previous_slow=100.0, fast=101.0, slow=100.0),
            "LONG",
        )
        self.assertEqual(
            crossover_direction(previous_fast=101.0, previous_slow=100.0, fast=99.0, slow=100.0),
            "SHORT",
        )
        self.assertIsNone(
            crossover_direction(previous_fast=99.0, previous_slow=100.0, fast=99.5, slow=100.0)
        )

    def test_zero_percentage_exits_are_disabled(self) -> None:
        self.assertIsNone(
            touched_exit(
                open_price=100.0,
                high=1000.0,
                low=1.0,
                entry_price=100.0,
                is_long=True,
                take_profit_pct=0.0,
                stop_loss_pct=0.0,
            )
        )

    def test_long_and_short_percentage_levels(self) -> None:
        self.assertEqual(
            touched_exit(
                open_price=100.0,
                high=111.0,
                low=99.0,
                entry_price=100.0,
                is_long=True,
                take_profit_pct=10.0,
                stop_loss_pct=5.0,
            ),
            "TARGET",
        )
        self.assertEqual(
            touched_exit(
                open_price=100.0,
                high=106.0,
                low=99.0,
                entry_price=100.0,
                is_long=False,
                take_profit_pct=10.0,
                stop_loss_pct=5.0,
            ),
            "STOP",
        )

    def test_same_bar_exit_uses_default_ohlc_path(self) -> None:
        self.assertEqual(
            touched_exit(
                open_price=108.0,
                high=111.0,
                low=94.0,
                entry_price=100.0,
                is_long=True,
                take_profit_pct=10.0,
                stop_loss_pct=5.0,
            ),
            "TARGET",
        )

    def test_config_defaults_and_concrete_exports(self) -> None:
        config = BacktestEngineConfig(
            initial_capital=100000.0, order_fraction=0.1,
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_period, 50)
        self.assertEqual(config.slow_period, 200)
        self.assertEqual(config.long_take_profit_pct, 0.0)
        self.assertTrue(issubclass(BacktestEngine, object))

    def test_invalid_period_order_is_rejected(self) -> None:
        config = BacktestEngineConfig(
            initial_capital=100000.0, order_fraction=0.1,
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            fast_period=200,
            slow_period=50,
        )
        with self.assertRaisesRegex(ValueError, "fast_period"):
            BacktestEngine(config)


if __name__ == "__main__":
    unittest.main()
