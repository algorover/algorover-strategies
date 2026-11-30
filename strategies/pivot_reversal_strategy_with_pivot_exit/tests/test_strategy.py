from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus
from nautilus_trader.common.component import TestClock
from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.portfolio.portfolio import Portfolio
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs

from strategies.pivot_reversal_strategy_with_pivot_exit.strategy import confirmed_pivot
from strategies.pivot_reversal_strategy_with_pivot_exit.strategy import loss_exit_hit
from strategies.pivot_reversal_strategy_with_pivot_exit.strategy import PivotReversalStrategy
from strategies.pivot_reversal_strategy_with_pivot_exit.strategy import PivotReversalStrategyConfig


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_DIR = Path(__file__).resolve().parents[1]


class PivotReversalStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        config = PivotReversalStrategyConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            left_bars=4,
            right_bars=2,
            loss_exit_percent=30.0,
            order_quantity=1.0,
            warmup_days=7,
        )
        strategy = PivotReversalStrategy(config)
        self.assertEqual(strategy.config.left_bars, 4)
        self.assertEqual(strategy.config.right_bars, 2)
        self.assertEqual(float(strategy.config.loss_exit_percent), 30.0)

    def test_pivot_requires_left_and_right_confirmation(self) -> None:
        highs = [10.0, 11.0, 12.0, 15.0, 13.0, 12.0, 11.0]
        lows = [12.0, 11.0, 10.0, 7.0, 9.0, 10.0, 11.0]
        self.assertEqual(
            confirmed_pivot(highs, left_bars=3, right_bars=3, find_high=True),
            15.0,
        )
        self.assertEqual(
            confirmed_pivot(lows, left_bars=3, right_bars=3, find_high=False),
            7.0,
        )
        self.assertIsNone(
            confirmed_pivot(highs[:-1], left_bars=3, right_bars=3, find_high=True),
        )

    def test_plateau_is_not_emitted_as_pivot(self) -> None:
        self.assertIsNone(
            confirmed_pivot(
                [10.0, 12.0, 15.0, 15.0, 13.0],
                left_bars=2,
                right_bars=2,
                find_high=True,
            ),
        )
        self.assertEqual(
            confirmed_pivot(
                [15.0, 12.0, 15.0, 14.0, 13.0],
                left_bars=2,
                right_bars=2,
                find_high=True,
            ),
            15.0,
        )

    def test_loss_exit_preserves_long_and_short_direction(self) -> None:
        self.assertTrue(
            loss_exit_hit(
                close=69.0,
                entry_price=100.0,
                is_long=True,
                loss_exit_percent=30.0,
            ),
        )
        self.assertFalse(
            loss_exit_hit(
                close=70.0,
                entry_price=100.0,
                is_long=True,
                loss_exit_percent=30.0,
            ),
        )
        self.assertTrue(
            loss_exit_hit(
                close=131.0,
                entry_price=100.0,
                is_long=False,
                loss_exit_percent=30.0,
            ),
        )
        self.assertFalse(
            loss_exit_hit(
                close=130.0,
                entry_price=100.0,
                is_long=False,
                loss_exit_percent=30.0,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        descriptor = resolve_strategy("pivot_reversal_strategy_with_pivot_exit", strategies_root=Path(__file__).resolve().parents[2])
        config = instantiate_config_class(descriptor.config_cls, strategy_values)
        strategy = descriptor.strategy_cls(config)

        self.assertIsInstance(config, PivotReversalStrategyConfig)
        self.assertIsInstance(strategy, PivotReversalStrategy)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(
            config.warmup_days,
            config.left_bars + config.right_bars + 1,
        )
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_discovery_exports_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy("pivot_reversal_strategy_with_pivot_exit", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, PivotReversalStrategy)
        self.assertIs(descriptor.config_cls, PivotReversalStrategyConfig)

    def test_entry_uses_native_stop_market_order(self) -> None:
        clock = TestClock()
        msgbus = MessageBus(trader_id=TestIdStubs.trader_id(), clock=clock)
        cache = Cache(database=None)
        instrument = TestInstrumentProvider.btcusdt_perp_binance()
        cache.add_instrument(instrument)
        portfolio = Portfolio(msgbus=msgbus, cache=cache, clock=clock)
        strategy = PivotReversalStrategy(
            PivotReversalStrategyConfig(
                instrument_id=INSTRUMENT,
                bar_type=BAR_TYPE,
                warmup_days=7,
            ),
        )
        strategy.register(
            trader_id=TestIdStubs.trader_id(),
            portfolio=portfolio,
            msgbus=msgbus,
            cache=cache,
            clock=clock,
        )
        strategy.instrument = instrument
        strategy.submit_order = MagicMock()  # type: ignore[method-assign]

        strategy._replace_entry(OrderSide.BUY, 100.0)

        strategy.submit_order.assert_called_once()
        order = strategy.submit_order.call_args.args[0]
        self.assertEqual(order.side, OrderSide.BUY)
        self.assertEqual(order.trigger_price.as_double(), 100.0)


if __name__ == "__main__":
    unittest.main()
