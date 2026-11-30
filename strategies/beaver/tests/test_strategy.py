from __future__ import annotations

import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.beaver import Beaver, BeaverConfig
from strategies.beaver.strategy import _trailing_lock_pct


class BeaverManagedSizingTests(unittest.TestCase):
    def _strategy(self) -> Beaver:
        strategy = Beaver(
            BeaverConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=5.0,
                order_fraction=0.25,
                max_total_exposure_fraction=0.25,
                max_equivalent_leverage=5.0,
                max_hold_hours=72,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _bar(self, close: float, ts_event: int) -> Bar:
        bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        price = Price.from_str(f"{close:.2f}")
        return Bar(
            bar_type=bar_type,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=Quantity.from_str("1.000"),
            ts_event=ts_event,
            ts_init=ts_event,
        )

    def test_managed_entry_preserves_margin_fraction_times_leverage(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with (
            patch(
                "strategies.beaver.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0, 5.0)
        self.assertEqual(quantity.as_double(), 6.25)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 125.0)
        self.assertEqual(payload["context"]["actual_notional"], 125.0)

    def test_existing_and_reserved_exposure_reject_another_entry(self) -> None:
        for gross, reserved in ((500.0, 0.0), (0.0, 500.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.beaver.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self._strategy()._position_quantity(10.0, 5.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_existing_trailing_lock_ladder_is_preserved(self) -> None:
        self.assertIsNone(_trailing_lock_pct(9.99))
        self.assertEqual(_trailing_lock_pct(10.0), 15.0)
        self.assertEqual(_trailing_lock_pct(100.0), 85.0)

    def test_stop_and_max_hold_exits_remain_reduce_only(self) -> None:
        strategy = self._strategy()
        now_ns = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        strategy._entry_price = 100.0
        strategy._entry_side = OrderSide.BUY
        strategy._entry_leverage = 5.0
        strategy._entry_ns = now_ns
        with (
            patch.object(Beaver, "portfolio", new_callable=PropertyMock, return_value=SimpleNamespace(is_flat=lambda instrument_id: False)),
            patch.object(strategy, "close_all_positions") as close,
        ):
            self.assertTrue(strategy._manage_open_position(self._bar(95.0, now_ns + 1), None))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)

        strategy._entry_price = 100.0
        strategy._entry_side = OrderSide.SELL
        strategy._entry_leverage = 5.0
        strategy._entry_ns = now_ns
        exit_ns = now_ns + 73 * 3_600_000_000_000
        with (
            patch.object(Beaver, "portfolio", new_callable=PropertyMock, return_value=SimpleNamespace(is_flat=lambda instrument_id: False)),
            patch.object(strategy, "close_all_positions") as close,
        ):
            self.assertTrue(strategy._manage_open_position(self._bar(100.0, exit_ns), None))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)


if __name__ == "__main__":
    unittest.main()
