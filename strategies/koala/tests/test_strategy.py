"""Koala package tests (Strategy Refactor V3)."""


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.koala import strategy as _module
from strategies.koala.strategy import Koala as _Strategy
from strategies.koala.strategy import KoalaConfig as _Config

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
        result = _Strategy._position_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "koala"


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
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.9},
    {'max_total_exposure_fraction': 1.5},
    {'phase1_max_loss_pct': 0.05},
    {'phase1_max_loss_pct': 200.0},
    {'leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["phase1_max_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_research_preset_matches_default_strategy_block():
    assert _v3_preset("research")["strategy"] == _v3_preset()["strategy"]


# --- exits, restart and latch ------------------------------------------------------

from types import MethodType as _MethodType

from strategies.koala.scoring import empty_state as _empty_state

_HOUR = 3_600_000_000_000


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, entry_price=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    state["positions"] = [_NS(avg_px_open=avg)] if (long or short) and record else []
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": "X.BINANCE"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), _exit_pending=False,
        _asset_key="ETHUSDT", _koala_state=_empty_state(), _signaled={},
        _entry_price=entry_price, _entry_leverage=2.0, _entry_ns=0 if entry_price else None,
        _peak_roe_pct=0.0, _loss_breach_count=0,
        log=_NS(info=lambda m: None),
        portfolio=_NS(is_net_long=lambda i: state["long"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    stub._enter = lambda price: calls.append(("enter", price))
    for name in ("_evaluate_bar", "_manage_long", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(close=100.0, ts=_HOUR):
    return _NS(close=_NS(as_double=lambda: close), ts_event=ts)


def test_flat_eligible_bar_enters():
    stub, calls, _ = _stub()
    stub._evaluate_bar(_vbar(), historical=False)
    assert calls == [("enter", 100.0)]


def test_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Fill 100, roe_leverage 2, phase1 30% ROE -> price 85.
    stub, calls, state = _stub(long=True, entry_price=99.0)
    stub._evaluate_bar(_vbar(85.01), historical=False)
    assert calls == []
    stub._evaluate_bar(_vbar(85.0, 2 * _HOUR), historical=False)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub._evaluate_bar(_vbar(100.0, 3 * _HOUR), historical=False)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_exit_latch_keeps_closing_until_flat():
    stub, calls, state = _stub(long=True, entry_price=100.0)
    stub._exit_pending = True
    stub._evaluate_bar(_vbar(), historical=False)
    assert calls == [("cancel",), ("close", True)]
    state.update(long=False, positions=[])
    stub._evaluate_bar(_vbar(ts=2 * _HOUR), historical=False)
    assert stub._exit_pending is False


def test_restart_rebuilds_entry_state_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub._evaluate_bar(_vbar(170.1), historical=False)
    assert calls == [] and stub._entry_price == 200.0
    stub._evaluate_bar(_vbar(170.0, 2 * _HOUR), historical=False)
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub._evaluate_bar(_vbar(), historical=False)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_foreign_short_position_is_closed():
    stub, calls, _ = _stub(short=True)
    stub._evaluate_bar(_vbar(), historical=False)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_open_long_never_adds():
    stub, calls, _ = _stub(long=True, entry_price=100.0)
    stub._evaluate_bar(_vbar(101.0), historical=False)
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    stub._evaluate_bar(_vbar(), historical=False)
    assert calls == []
