from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity

from strategies.best_tradingview_strategy.strategy import BestTradingViewStrategy
from strategies.best_tradingview_strategy.strategy import BestTradingViewStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BestTradingViewStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "best_tradingview_strategy",
            strategies_root=PACKAGE_ROOT.parent,
        )

        self.assertIs(descriptor.strategy_cls, BestTradingViewStrategy)
        self.assertIs(descriptor.config_cls, BestTradingViewStrategyConfig)

    def test_default_config_is_a_valid_recommended_preset(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(BestTradingViewStrategyConfig, payload["strategy"])

        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_entry_direction_preserves_lower_band_crossings(self) -> None:
        self.assertEqual(
            BestTradingViewStrategy._entry_side(
                close=91.0,
                lower=90.0,
                previous_close=89.0,
                previous_lower=90.0,
                fast=101.0,
                slow=100.0,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            BestTradingViewStrategy._entry_side(
                close=89.0,
                lower=90.0,
                previous_close=91.0,
                previous_lower=90.0,
                fast=99.0,
                slow=100.0,
            ),
            OrderSide.SELL,
        )

    def test_entry_rejects_wrong_trend_or_non_crossing_touch(self) -> None:
        self.assertIsNone(
            BestTradingViewStrategy._entry_side(
                close=91.0,
                lower=90.0,
                previous_close=89.0,
                previous_lower=90.0,
                fast=99.0,
                slow=100.0,
            ),
        )
        self.assertIsNone(
            BestTradingViewStrategy._entry_side(
                close=89.0,
                lower=90.0,
                previous_close=89.0,
                previous_lower=90.0,
                fast=99.0,
                slow=100.0,
            ),
        )

    def test_trailing_exit_activates_and_tracks_both_directions(self) -> None:
        exited, extreme = BestTradingViewStrategy._advance_trailing_exit(
            is_long=True,
            high=109.0,
            low=95.0,
            entry_reference=100.0,
            activation_distance=10.0,
            offset_distance=5.0,
            extreme=None,
        )
        self.assertFalse(exited)
        self.assertIsNone(extreme)

        exited, extreme = BestTradingViewStrategy._advance_trailing_exit(
            is_long=True,
            high=112.0,
            low=108.0,
            entry_reference=100.0,
            activation_distance=10.0,
            offset_distance=5.0,
            extreme=None,
        )
        self.assertFalse(exited)
        self.assertEqual(extreme, 112.0)

        exited, extreme = BestTradingViewStrategy._advance_trailing_exit(
            is_long=False,
            high=92.0,
            low=88.0,
            entry_reference=100.0,
            activation_distance=10.0,
            offset_distance=5.0,
            extreme=None,
        )
        self.assertFalse(exited)
        self.assertEqual(extreme, 88.0)

        exited, extreme = BestTradingViewStrategy._advance_trailing_exit(
            is_long=False,
            high=94.0,
            low=87.0,
            entry_reference=100.0,
            activation_distance=10.0,
            offset_distance=5.0,
            extreme=88.0,
        )
        self.assertTrue(exited)
        self.assertEqual(extreme, 87.0)

    def test_sma_and_crossover_use_pine_semantics(self) -> None:
        values = deque([1.0, 2.0, 3.0], maxlen=3)
        self.assertEqual(BestTradingViewStrategy._sma(values, 3), 2.0)
        self.assertTrue(BestTradingViewStrategy._crossed_above(2.0, 1.0, 1.0, 1.0))
        self.assertFalse(BestTradingViewStrategy._crossed_above(1.0, 1.0, 0.0, 1.0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)

    def _managed_strategy(self) -> BestTradingViewStrategy:
        strategy = BestTradingViewStrategy(BestTradingViewStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_current_equity_and_rejects_filled_or_reserved(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.best_tradingview_strategy.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 10.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")

        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.best_tradingview_strategy.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")

    def test_reversal_closes_reduce_only_then_opens_on_a_later_flat_bar(self) -> None:
        strategy = self._managed_strategy()
        long_portfolio = SimpleNamespace(is_net_long=lambda _i: True, is_net_short=lambda _i: False)
        with (
            patch.object(BestTradingViewStrategy, "portfolio", new_callable=PropertyMock, return_value=long_portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy._enter(OrderSide.SELL, 10.0)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            submit.assert_not_called()
            self.assertEqual(strategy._pending_reversal, OrderSide.SELL)

        strategy.bollinger = SimpleNamespace(initialized=True, lower=9.0)
        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _i: False,
            is_net_short=lambda _i: False,
            is_flat=lambda _i: True,
        )
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            high=SimpleNamespace(as_double=lambda: 10.0),
            low=SimpleNamespace(as_double=lambda: 10.0),
            close=SimpleNamespace(as_double=lambda: 10.0),
        )
        with (
            patch.object(strategy, "_record_bar", return_value=(10.0, 1.0, 2.0)),
            patch.object(strategy, "_has_pending_orders", return_value=False),
            patch.object(BestTradingViewStrategy, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy.on_bar(bar)
        submit.assert_called_once_with(OrderSide.SELL, 10.0)
        self.assertIsNone(strategy._pending_reversal)


if __name__ == "__main__":
    unittest.main()
