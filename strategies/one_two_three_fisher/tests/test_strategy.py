from __future__ import annotations

import unittest

from strategies.one_two_three_fisher.strategy import combined_direction
from strategies.one_two_three_fisher.strategy import fisher_step
from strategies.one_two_three_fisher.strategy import reversal_state


class SignalRulesTest(unittest.TestCase):
    def test_reversal_short_rule_matches_source(self) -> None:
        self.assertEqual(
            reversal_state(
                (105.0, 100.0, 95.0),
                fast=40.0,
                slow=35.0,
                level=50.0,
                previous=1,
            ),
            -1,
        )

    def test_fisher_rising_value_sets_long_state(self) -> None:
        value, fisher, direction = fisher_step(
            10.0,
            (1.0, 5.0, 10.0),
            previous_value=0.0,
            previous_fisher=0.0,
            previous_direction=0,
        )
        self.assertGreater(value, 0.0)
        self.assertGreater(fisher, 0.0)
        self.assertEqual(direction, 1)

    def test_flat_fisher_window_preserves_state(self) -> None:
        self.assertEqual(
            fisher_step(
                5.0,
                (5.0, 5.0),
                previous_value=0.2,
                previous_fisher=0.3,
                previous_direction=-1,
            ),
            (0.2, 0.3, -1),
        )

    def test_combo_requires_agreement_and_supports_source_reverse_flag(self) -> None:
        self.assertEqual(combined_direction(1, -1, trade_reverse=False), 0)
        self.assertEqual(combined_direction(1, 1, trade_reverse=True), -1)

    def test_empty_fisher_window_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "window"):
            fisher_step(
                1.0,
                (),
                previous_value=0.0,
                previous_fisher=0.0,
                previous_direction=0,
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.one_two_three_fisher import strategy as _module
from strategies.one_two_three_fisher.strategy import OneTwoThreeFisher as _Strategy
from strategies.one_two_three_fisher.strategy import OneTwoThreeFisherConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "one-two-three-fisher"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.8},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639246)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and restart -------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in ('_risk_exit_hit', '_flip', 'on_position_closed', '_latch_exit', '_is_flat', '_has_pending_orders', 'on_bar'):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _run(stub, direction, bar=None):
    # 0 = no new signal (hold the current side); "x" = components disagree (flat state).
    held = 1 if stub.portfolio.is_net_long(None) else -1 if stub.portfolio.is_net_short(None) else 0
    stub._process = stub._collect_source_bar = lambda b: 0 if direction == "x" else (direction or held)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _gstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _gstub(pending=True)
    _run(stub, 1)
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _gstub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _gstub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=200.5, close=200.0, open_=200.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=200.5, close=200.0, open_=200.0))
    assert calls == [("cancel",), ("close", True)]



def test_disagreement_closes_reduce_only_without_entry():
    stub, calls, _ = _gstub(long=True)
    _run(stub, "x")
    assert calls == [("close", True)] and not stub._exit_pending


def test_same_direction_does_not_add():
    stub, calls, _ = _gstub(long=True)
    _run(stub, 1)
    assert calls == []
