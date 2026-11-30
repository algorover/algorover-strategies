from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.btc_bot.strategy import BtcBot
from strategies.btc_bot.strategy import BtcBotConfig
from strategies.btc_bot.strategy import WeeklyPivotTracker


def timestamp_ns(value: str) -> int:
    """Convert an ISO date into the nanosecond timestamp expected by the tracker."""
    parsed = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1_000_000_000)


class BtcBotTests(unittest.TestCase):
    def test_config_constructs_with_fmz_defaults(self) -> None:
        config = BtcBotConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0,
            order_fraction=1.0,
        )
        strategy = BtcBot(config)
        self.assertEqual(config.length, 21)
        self.assertEqual(config.stop_loss_pct, 15.0)
        self.assertTrue(config.allow_long)
        self.assertFalse(config.allow_short)
        self.assertIsNotNone(strategy)

    def test_weekly_pivot_uses_previous_completed_week(self) -> None:
        tracker = WeeklyPivotTracker(factor=2.0)
        self.assertIsNone(tracker.update(timestamp_ns("2026-05-04"), 110.0, 90.0, 100.0))
        self.assertIsNone(tracker.update(timestamp_ns("2026-05-10"), 120.0, 80.0, 110.0))
        levels = tracker.update(timestamp_ns("2026-05-11"), 130.0, 100.0, 120.0)
        self.assertIsNotNone(levels)
        assert levels is not None
        expected_pivot = (120.0 + 80.0 + 110.0) / 3.0
        self.assertAlmostEqual(levels.r3, 120.0 + 2.0 * (expected_pivot - 80.0))

    def test_first_three_exit_percentages_must_leave_fourth_stage(self) -> None:
        config = BtcBotConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            qty_percent1=40.0,
            qty_percent2=30.0,
            qty_percent3=30.0,
            initial_capital=10000.0,
            order_fraction=1.0,
        )
        with self.assertRaisesRegex(ValueError, "must total less than 100"):
            BtcBot(config)

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        config = BtcBotConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=1.0,
        )
        strategy = BtcBot(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.btc_bot.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._quantity(10.0)
        self.assertAlmostEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.btc_bot.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._quantity(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")


if __name__ == "__main__":
    unittest.main()
