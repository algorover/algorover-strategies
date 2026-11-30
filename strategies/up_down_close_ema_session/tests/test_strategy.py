"""Focused tests for the FMZ 436755 migration."""
from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.up_down_close_ema_session import __all__
from strategies.up_down_close_ema_session.strategy import UpDownCloseEmaSessionConfig
from strategies.up_down_close_ema_session.strategy import UpDownCloseEmaSessionSignal


class UpDownCloseEmaSessionSignalTest(unittest.TestCase):
    def test_source_defaults_emit_long_and_short_reversals(self) -> None:
        signal = UpDownCloseEmaSessionSignal()
        start = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        for index in range(10):
            direction = signal.update(start + timedelta(hours=index), 100.0 + index)
        self.assertEqual(direction, "LONG")
        self.assertIsNone(signal.update(start + timedelta(hours=10), 111.0))

        current = start + timedelta(hours=11)
        direction = None
        for index in range(24):
            current += timedelta(hours=1)
            candidate = signal.update(current, 110.0 - index * 2.0)
            if candidate is not None:
                direction = candidate
                break
        self.assertEqual(direction, "SHORT")

    def test_sessions_use_inclusive_start_and_exclusive_end(self) -> None:
        signal = UpDownCloseEmaSessionSignal(lookback=2, ema_period=2)
        day = datetime(2026, 5, 20, tzinfo=timezone.utc)
        signal.update(day + timedelta(hours=8), 100.0)
        self.assertIsNone(signal.update(day + timedelta(hours=8, minutes=59), 101.0))
        self.assertEqual(signal.update(day + timedelta(hours=9), 102.0), "LONG")

        second = UpDownCloseEmaSessionSignal(lookback=2, ema_period=2)
        second.update(day + timedelta(hours=11), 100.0)
        second.update(day + timedelta(hours=11, minutes=30), 101.0)
        self.assertIsNone(second.update(day + timedelta(hours=12), 102.0))

    def test_tie_suppresses_a_new_signal(self) -> None:
        signal = UpDownCloseEmaSessionSignal(lookback=2, ema_period=2)
        start = datetime(2026, 5, 20, 9, tzinfo=timezone.utc)
        self.assertIsNone(signal.update(start, 100.0))
        self.assertEqual(signal.update(start + timedelta(minutes=15), 101.0), "LONG")
        self.assertIsNone(signal.update(start + timedelta(minutes=30), 100.0))

    def test_ema_filter_suppresses_up_majority_below_ema(self) -> None:
        signal = UpDownCloseEmaSessionSignal(lookback=5, ema_period=2)
        start = datetime(2026, 5, 20, 9, tzinfo=timezone.utc)
        closes = [100.0, 110.0, 120.0, 130.0, 125.0, 124.0]
        results = [
            signal.update(start + timedelta(minutes=index * 15), close)
            for index, close in enumerate(closes)
        ]
        self.assertIsNone(results[-1])

    def test_rejects_invalid_or_unordered_bars(self) -> None:
        signal = UpDownCloseEmaSessionSignal()
        now = datetime(2026, 5, 20, 9, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "positive"):
            signal.update(now, 0.0)
        signal.update(now, 100.0)
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            signal.update(now, 101.0)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.up_down_close_ema_session as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = UpDownCloseEmaSessionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback, 20)
        self.assertEqual(config.ema_period, 50)
        self.assertEqual(config.session1_start_minute, 540)
        self.assertEqual(config.session1_end_minute, 720)
        self.assertEqual(config.session2_start_minute, 780)
        self.assertEqual(config.session2_end_minute, 960)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy_config = UpDownCloseEmaSessionConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "up_down_close_ema_session", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "UpDownCloseEmaSessionStrategy")
        self.assertEqual(resolved.config_cls.__name__, "UpDownCloseEmaSessionConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.up_down_close_ema_session import strategy as _module
from strategies.up_down_close_ema_session.strategy import UpDownCloseEmaSessionStrategy as _Strategy
from strategies.up_down_close_ema_session.strategy import UpDownCloseEmaSessionConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "up-down-close-ema-session"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed 1 BTC x BTCUSDT 1d median 63924.6 (2026-05-22..2026-08-20) = 63924.6 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 10 * 0.0639246)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- V3 routing, stop, restart and latch behaviour ---------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", composite_bar_type=None,
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _advance=lambda *a, **kw: live["signal"],
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=lambda side, price: calls.append(("open", side, price)),
    )
    for name in ("_route", "_stop_hit", "_latch_exit", "_is_flat", "_on_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar):
    _Strategy.on_bar(stub, bar)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_signal_opens_through_sizing_path():
    stub, calls, live = _stub(signal=1)
    _run(stub, _mbar())
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_same_side_signal_does_not_add():
    stub, calls, live = _stub(long=True, signal=1)
    _run(stub, _mbar())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _run(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    live["signal"] = 1
    _run(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    live["signal"] = 0
    _run(stub, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, live = _stub(long=True, avg=200.0)
    _run(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _run(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, live = _stub(long=True, record=False)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, live = _stub(pending=True, signal=1)
    _run(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls[:2] == [("cancel",), ("close", True)] and stub._deferred_entry is None


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=1)
    _run(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _opens(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # pending order -> no entry
    assert not _opens(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_short_stop_at_exact_boundary():
    stub, calls, live = _stub(short=True)
    _run(stub, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _run(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()
