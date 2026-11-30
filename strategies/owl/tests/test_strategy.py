from __future__ import annotations

from strategies.owl import scoring
from strategies.owl.strategy import _trailing_lock_pct


def test_trailing_lock_ladder_matches_source():
    assert _trailing_lock_pct(4.9) is None
    assert _trailing_lock_pct(5.0) == 20.0
    assert _trailing_lock_pct(20.0) == 50.0
    assert _trailing_lock_pct(80.0) == 88.0


def test_thesis_leverage_is_capped_by_max_leverage():
    assert scoring.get_leverage_for_score(20.0, max_leverage=2.0) == 2.0
    assert scoring.get_leverage_for_score(0.0, max_leverage=10.0) == 7.0


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.owl import strategy as _module
from strategies.owl.strategy import Owl as _Strategy
from strategies.owl.strategy import OwlConfig as _Config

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
    assert event["strategy_slug"] == "owl"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_roe_pct': 0.05},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_roe_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_research_preset_matches_default_strategy_block():
    assert _v3_preset("research")["strategy"] == _v3_preset()["strategy"]


# --- exits, latch, restart and size multiplier --------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _ostub(*, position=False, record=True, pending=False):
    calls = []
    state = {"position": position, "pending": pending,
             "positions": [_NS(avg_px_open=100.0)] if position and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), log=_NS(info=lambda m: None),
        portfolio=_NS(is_flat=lambda i: not state["position"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _entry_price=None, _entry_side=None, _entry_leverage=1.0,
        _entry_ns=None, _peak_roe_pct=0.0,
    )
    for name in ("_handle_position", "_exit_reason", "_latch_exit", "_has_pending", "_clear_entry_state",
                 "_position_roe_pct", "_average_entry_price"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _arm(stub, side=_Side.BUY):
    stub._entry_price, stub._entry_side, stub._entry_leverage, stub._entry_ns = 100.0, side, 2.0, 0


def _obar(close=100.0, ts=0):
    return _NS(close=_NS(as_double=lambda: close), ts_event=ts)


def test_flat_account_allows_entry_path():
    stub, calls, _ = _ostub()
    assert stub._handle_position(_obar(), None) is False and calls == []


def test_healthy_position_blocks_entry_without_orders():
    stub, calls, _ = _ostub(position=True)
    _arm(stub)
    assert stub._handle_position(_obar(99.0), None) is True and calls == []


def test_roe_stop_loss_latches_reduce_only_close():
    stub, calls, state = _ostub(position=True)
    _arm(stub)
    assert stub._handle_position(_obar(82.6), None) is True and calls == []
    assert stub._handle_position(_obar(82.5), None) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._entry_price is None
    state.update(position=False, positions=[], pending=True)
    assert stub._handle_position(_obar(), None) is True and stub._exit_pending
    state["pending"] = False
    assert stub._handle_position(_obar(), None) is False and not stub._exit_pending


def test_short_roe_stop_loss():
    stub, calls, _ = _ostub(position=True)
    _arm(stub, _Side.SELL)
    stub._handle_position(_obar(117.5), None)
    assert calls == [("cancel",), ("close", True)]


def test_opposite_fade_latches_close():
    stub, calls, _ = _ostub(position=True)
    _arm(stub)
    stub._handle_position(_obar(100.0), {"direction": "SHORT"})
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_entry_state_is_closed():
    stub, calls, _ = _ostub(position=True)
    assert stub._handle_position(_obar(), None) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _ostub(position=True, record=False)
    _arm(stub)
    stub._handle_position(_obar(), None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_entry_passes_bounded_thesis_size_multiplier_and_seeds_state_only_when_sized():
    seen = []
    stub = _NS(instrument=object(), config=_NS(instrument_id=_INSTRUMENT, max_leverage=2.0),
               order_factory=_NS(market=lambda **kw: kw), submit_order=lambda o: seen.append(o),
               _entry_price=None, _entry_side=None, _entry_leverage=1.0, _entry_ns=None,
               _peak_roe_pct=0.0, _last_signal_ns=None, _last_entry_ns=None, _entries_today=0)
    stub._qty = lambda price, multiplier: seen.append(multiplier)
    _Strategy._enter(stub, _Side.SELL, 100.0, 1.0, 5)
    assert seen == [0.5] and stub._entry_price is None and stub._entries_today == 0
    seen.clear()
    stub._qty = lambda price, multiplier: (seen.append(multiplier), 1.5)[1]
    _Strategy._enter(stub, _Side.SELL, 100.0, 2.0, 5)
    assert seen[0] == 1.0 and seen[1]["quantity"] == 1.5
    assert stub._entry_price == 100.0 and stub._entry_leverage == 2.0 and stub._entries_today == 1


def test_size_multiplier_scales_sizing(capsys):
    stub = _sizing_stub()
    snapshot = _NS(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot):
        full = _Strategy._qty(stub, 100.0)
        half = _Strategy._qty(stub, 100.0, 0.5)
    assert float(half) == pytest.approx(float(full) / 2, abs=0.01)
