from __future__ import annotations

import ast

from datetime import date
from datetime import datetime
from datetime import timezone
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.intraday_etf_momentum.strategy import IntradayEtfMomentum
from strategies.intraday_etf_momentum.strategy import IntradayEtfMomentumConfig
from strategies.intraday_etf_momentum.strategy import close_minutes
from strategies.intraday_etf_momentum.strategy import next_session_checkpoints
from strategies.intraday_etf_momentum.strategy import sign


class IntradayEtfMomentumTests(unittest.TestCase):
    def test_sign_matches_source_zero_behavior(self) -> None:
        self.assertEqual((sign(1.0), sign(-1.0), sign(0.0)), (1, -1, 0))

    def test_close_minutes_covers_normal_and_early_sessions(self) -> None:
        self.assertEqual(close_minutes(date(2026, 6, 1)), 16 * 60)
        self.assertEqual(close_minutes(date(2025, 11, 28)), 13 * 60)

    def test_default_preset_preserves_three_etfs_and_thirty_minutes(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        self.assertEqual([item.split(":", 1)[0] for item in strategy["instrument_ids"]], ["SPY", "IWM", "IYR"])
        self.assertEqual(strategy["return_bar_count"], 30)
        self.assertEqual(preset["backtest"]["venues"]["ALPACA"]["starting_balance"], 50000)
        IntradayEtfMomentumConfig(
            instrument_ids=tuple(InstrumentId.from_str(item) for item in strategy["instrument_ids"]),
            bar_types=tuple(BarType.from_str(item) for item in strategy["bar_types"]),
            return_bar_count=strategy["return_bar_count"],
                        warmup_days=strategy["warmup_days"], evaluation_start_ns=1,
        )


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.intraday_etf_momentum.strategy")
        self.assertTrue(module.protective_stop_hit(side="LONG", entry=100.0, price=95.0, stop_loss_pct=0.05))
        self.assertFalse(module.protective_stop_hit(side="LONG", entry=100.0, price=96.0, stop_loss_pct=0.05))
        self.assertTrue(module.protective_stop_hit(side="SHORT", entry=100.0, price=105.0, stop_loss_pct=0.05))
        tree = ast.parse((Path(__file__).resolve().parents[1] / "strategy.py").read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "capital_fraction_decision"
        ]
        self.assertTrue(calls)
        for call in calls:
            names = {keyword.arg for keyword in call.keywords}
            self.assertTrue({"current_equity", "current_gross_exposure", "reserved_open_order_exposure"} <= names)
        preset = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8"))
        for key in (
            "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
            "max_total_exposure_fraction", "stop_loss_pct",
        ):
            self.assertIn(key, preset["strategy"])
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertNotIn("leg_fraction", preset["strategy"])
        strategy_cls = next(
            cls for cls in vars(module).values()
            if isinstance(cls, type) and hasattr(cls, "_sized_quantity")
        )
        strategy = SimpleNamespace(
            config=SimpleNamespace(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=1.0,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                instrument_id="SPY:ARCA.ALPACA",
                instrument_ids=("SPY:ARCA.ALPACA",),
            ),
            portfolio=object(),
            cache=object(),
        )
        strategy._exposure_ids = strategy_cls._exposure_ids.__get__(strategy, strategy_cls)
        instrument = SimpleNamespace(
            id="SPY:ARCA.ALPACA",
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: raw,
        )
        blocked = SimpleNamespace(current_equity=100000.0, current_gross_exposure=100000.0, reserved_open_order_exposure=0.0)
        with patch.object(module, "account_exposure_snapshot", return_value=blocked):
            self.assertIsNone(strategy_cls._sized_quantity(strategy, instrument, 100.0))
        reserved = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=100000.0)
        with patch.object(module, "account_exposure_snapshot", return_value=reserved):
            self.assertIsNone(strategy_cls._sized_quantity(strategy, instrument, 100.0))
        open_book = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        with patch.object(module, "account_exposure_snapshot", return_value=open_book):
            quantity = strategy_cls._sized_quantity(strategy, instrument, 100.0)
        self.assertAlmostEqual(float(quantity), 1000.0)


def _utc_ns(*args: int) -> int:
    return int(datetime(*args, tzinfo=timezone.utc).timestamp()) * 1_000_000_000


def _order(client_order_id: str, *, reduce_only: bool, pending_cancel: bool = False):
    return SimpleNamespace(
        client_order_id=client_order_id,
        is_reduce_only=reduce_only,
        is_pending_cancel=pending_cancel,
    )


def _exit_strategy(*, positions, open_orders=(), inflight_orders=()):
    """Stand-in for the strategy that records cancels, closes and log errors."""
    calls: list[tuple] = []
    strategy = SimpleNamespace(
        id="S-001",
        calls=calls,
        errors=[],
        config=SimpleNamespace(instrument_ids=("SPY", "IWM")),
        cache=SimpleNamespace(
            orders_open=lambda **_kwargs: list(open_orders),
            orders_inflight=lambda **_kwargs: list(inflight_orders),
            positions_open=lambda **_kwargs: list(positions),
        ),
        cancel_order=lambda order: calls.append(("cancel", order.client_order_id)),
        close_all_positions=lambda instrument_id, reduce_only: calls.append(("close", instrument_id, reduce_only)),
    )
    strategy.log = SimpleNamespace(error=strategy.errors.append)
    strategy._working_orders = IntradayEtfMomentum._working_orders.__get__(strategy)
    return strategy


class SessionExitTests(unittest.TestCase):
    """EP-406: exits follow the New York clock, not the arrival of the 15:59 bar."""

    def test_checkpoints_sit_before_the_close(self) -> None:
        exit_ns, retry_ns, close_ns = next_session_checkpoints(_utc_ns(2026, 11, 9, 17, 0))
        self.assertEqual(exit_ns, _utc_ns(2026, 11, 9, 20, 59))
        self.assertEqual(retry_ns, _utc_ns(2026, 11, 9, 20, 59, 30))
        self.assertEqual(close_ns, _utc_ns(2026, 11, 9, 21, 0))

    def test_checkpoints_follow_daylight_saving_time(self) -> None:
        exit_ns, _retry_ns, close_ns = next_session_checkpoints(_utc_ns(2026, 7, 8, 12, 0))
        self.assertEqual(exit_ns, _utc_ns(2026, 7, 8, 19, 59))
        self.assertEqual(close_ns, _utc_ns(2026, 7, 8, 20, 0))

    def test_checkpoints_use_the_early_close(self) -> None:
        exit_ns, _retry_ns, close_ns = next_session_checkpoints(_utc_ns(2026, 11, 27, 12, 0))
        self.assertEqual(exit_ns, _utc_ns(2026, 11, 27, 17, 59))
        self.assertEqual(close_ns, _utc_ns(2026, 11, 27, 18, 0))

    def test_checkpoints_roll_to_the_next_weekday(self) -> None:
        late_friday = _utc_ns(2026, 11, 13, 20, 59, 1)
        exit_ns, _retry_ns, _close_ns = next_session_checkpoints(late_friday)
        self.assertEqual(exit_ns, _utc_ns(2026, 11, 16, 20, 59))
        saturday = _utc_ns(2026, 11, 14, 15, 0)
        self.assertEqual(next_session_checkpoints(saturday)[0], _utc_ns(2026, 11, 16, 20, 59))

    def test_scheduling_registers_three_alerts_once(self) -> None:
        alerts: list[tuple] = []
        strategy = SimpleNamespace(
            clock=SimpleNamespace(
                timestamp_ns=lambda: _utc_ns(2026, 11, 9, 17, 0),
                timer_names=[],
                set_time_alert_ns=lambda name, when, callback: alerts.append((name, when, callback)),
            ),
            _on_session_exit=lambda event: None,
            _on_session_close=lambda event: None,
        )
        strategy._set_alert = IntradayEtfMomentum._set_alert.__get__(strategy)
        IntradayEtfMomentum._schedule_session_checkpoints(strategy)
        self.assertEqual([item[1] for item in alerts], [
            _utc_ns(2026, 11, 9, 20, 59),
            _utc_ns(2026, 11, 9, 20, 59, 30),
            _utc_ns(2026, 11, 9, 21, 0),
        ])
        strategy.clock.timer_names = [item[0] for item in alerts]
        IntradayEtfMomentum._schedule_session_checkpoints(strategy)
        self.assertEqual(len(alerts), 3)

    def test_open_positions_are_closed_reduce_only(self) -> None:
        strategy = _exit_strategy(positions=[object()])
        IntradayEtfMomentum._flatten_for_session_close(strategy, "SPY")
        self.assertEqual(strategy.calls, [("close", "SPY", True)])

    def test_no_position_means_no_order(self) -> None:
        strategy = _exit_strategy(positions=[])
        IntradayEtfMomentum._flatten_for_session_close(strategy, "SPY")
        self.assertEqual(strategy.calls, [])

    def test_unfilled_entry_is_cancelled_and_position_closed(self) -> None:
        entry = _order("entry", reduce_only=False)
        stuck = _order("stuck", reduce_only=False, pending_cancel=True)
        strategy = _exit_strategy(positions=[object()], open_orders=[entry, stuck], inflight_orders=[entry])
        IntradayEtfMomentum._flatten_for_session_close(strategy, "SPY")
        self.assertEqual(strategy.calls, [("cancel", "entry"), ("close", "SPY", True)])

    def test_exit_already_in_flight_is_not_duplicated(self) -> None:
        exit_order = _order("exit", reduce_only=True)
        strategy = _exit_strategy(positions=[object()], inflight_orders=[exit_order])
        IntradayEtfMomentum._flatten_for_session_close(strategy, "SPY")
        self.assertEqual(strategy.calls, [])

    def test_one_failing_instrument_does_not_block_the_others(self) -> None:
        handled: list[str] = []

        def flatten(instrument_id) -> None:
            if instrument_id == "SPY":
                raise RuntimeError("boom")
            handled.append(instrument_id)

        strategy = _exit_strategy(positions=[])
        strategy._flatten_for_session_close = flatten
        IntradayEtfMomentum._on_session_exit(strategy, None)
        self.assertEqual(handled, ["IWM"])
        self.assertEqual(len(strategy.errors), 1)
        self.assertIn("INTRADAY_EXIT_FAILED", strategy.errors[0])

    def test_unfinished_exit_is_reported_at_the_close(self) -> None:
        strategy = _exit_strategy(positions=[object()], open_orders=[_order("exit", reduce_only=True)])
        IntradayEtfMomentum._report_unfinished_exit(strategy)
        self.assertEqual(len(strategy.errors), 2)
        self.assertTrue(all("INTRADAY_EXIT_INCOMPLETE" in message for message in strategy.errors))
        clean = _exit_strategy(positions=[])
        IntradayEtfMomentum._report_unfinished_exit(clean)
        self.assertEqual(clean.errors, [])

    def test_close_always_schedules_the_next_session(self) -> None:
        scheduled: list[int] = []
        strategy = _exit_strategy(positions=[])

        def failing_report() -> None:
            raise RuntimeError("boom")

        strategy._report_unfinished_exit = failing_report
        strategy._schedule_session_checkpoints = lambda: scheduled.append(1)
        with self.assertRaises(RuntimeError):
            IntradayEtfMomentum._on_session_close(strategy, None)
        self.assertEqual(scheduled, [1])


if __name__ == "__main__":
    unittest.main()
