from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from strategies.best_supertrend_strategy.strategy import BestSupertrendStrategy
from strategies.best_supertrend_strategy.strategy import BestSupertrendStrategyConfig
from strategies.best_supertrend_strategy.strategy import DAY_NS
from strategies.best_supertrend_strategy.strategy import DailySupertrendFromBars
from strategies.best_supertrend_strategy.strategy import PineSupertrendState
from strategies.best_supertrend_strategy.strategy import SmaCrossState
from strategies.best_supertrend_strategy.strategy import entry_signal


class BestSupertrendRulesTest(unittest.TestCase):
    def _strategy(self) -> BestSupertrendStrategy:
        config = BestSupertrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.1,
            max_equivalent_leverage=1.0,
        )
        strategy = BestSupertrendStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_pine_supertrend_waits_for_full_atr_period(self) -> None:
        indicator = PineSupertrendState(period=3, factor=3.0)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(12.0, 10.0, 11.0))
        self.assertEqual(indicator.update(13.0, 11.0, 12.0), 6.0)

    def test_daily_line_is_published_only_on_the_next_day(self) -> None:
        aggregate = DailySupertrendFromBars(period=1, factor=1.0)
        day_one_close = DAY_NS
        self.assertIsNone(aggregate.update(day_one_close, 11.0, 9.0, 10.0))
        self.assertEqual(aggregate.update(day_one_close + 2 * 60 * 60 * 1_000_000_000, 12.0, 10.0, 11.0), 8.0)

    def test_sma_regime_stays_empty_until_both_cross_types_exist(self) -> None:
        state = SmaCrossState(fast_length=1, slow_length=2)
        self.assertEqual(state.update(2.0), (None, False, False))
        self.assertEqual(state.update(2.0), (None, False, False))
        self.assertEqual(state.update(1.0), (None, False, True))
        self.assertEqual(state.update(3.0), ("LONG", True, False))
        self.assertEqual(state.update(1.0), ("SHORT", False, True))

    def test_entry_direction_and_order_mode_match_source(self) -> None:
        self.assertEqual(entry_signal(101.0, 100.0, "LONG", "Longs+Shorts"), "LONG")
        self.assertEqual(entry_signal(99.0, 100.0, "SHORT", "Longs+Shorts"), "SHORT")
        self.assertIsNone(entry_signal(101.0, 100.0, "LONG", "ShortsOnly"))
        self.assertIsNone(entry_signal(99.0, 100.0, "SHORT", "LongsOnly"))
        self.assertIsNone(entry_signal(99.0, 100.0, "LONG", "Longs+Shorts"))

    def test_invalid_indicator_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            PineSupertrendState(period=0, factor=3.0)
        with self.assertRaisesRegex(ValueError, "factor"):
            PineSupertrendState(period=3, factor=0.0)
        with self.assertRaisesRegex(ValueError, "SMA lengths"):
            SmaCrossState(fast_length=0, slow_length=20)

    def test_managed_entry_uses_current_equity_and_rejects_filled_or_reserved(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with patch(
            "strategies.best_supertrend_strategy.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["actual_notional"], 100.0)

        for gross, reserved in ((10.0, 0.0), (0.0, 10.0)):
            output = StringIO()
            with patch(
                "strategies.best_supertrend_strategy.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")

    def test_opposite_signal_closes_reduce_only_before_deferred_entry(self) -> None:
        strategy = self._strategy()
        long_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: True,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: False,
        )
        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        with (
            patch.object(BestSupertrendStrategy, "portfolio", new_callable=PropertyMock, return_value=long_portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy._enter("SHORT", 10.0)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            submit.assert_not_called()
            self.assertEqual(strategy._pending_reversal, "SHORT")
        with (
            patch.object(BestSupertrendStrategy, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_has_pending_orders", return_value=False),
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy._process_bar(
                SimpleNamespace(
                    high=SimpleNamespace(as_double=lambda: 10.0),
                    low=SimpleNamespace(as_double=lambda: 10.0),
                    close=SimpleNamespace(as_double=lambda: 10.0),
                    ts_event=1,
                ),
                allow_orders=True,
            )
        submit.assert_called_once_with("SHORT", 10.0)
        self.assertIsNone(strategy._pending_reversal)


if __name__ == "__main__":
    unittest.main()
