"""Hare package tests (Strategy Refactor V3)."""
from strategies.hare.strategy import _in_session, _parse_hhmm


def test_session_windows():
    assert _parse_hhmm("13:30") == 810
    assert _in_session(8 * 60) == (True, "london")
    assert _in_session(20 * 60) == (False, None)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.hare import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Hare
_CFG = _module.HareConfig
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._position_quantity(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hare"


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}
    submits = [n for n in _ast.walk(tree) if isinstance(n, _ast.Attribute) and n.attr == "submit_order"]
    assert len(submits) == 1


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.224)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


MIN = 60_000_000_000


def test_v3_research_preset_matches_default_strategy_block():
    assert _preset("research")["strategy"] == _preset()["strategy"]


def test_v3_top_tier_matches_source_margin_times_leverage():
    cfg = _preset()["strategy"]
    top = min(cfg["margin_pct"] * 1.4, cfg["max_margin_pct"]) / 100.0 * cfg["max_leverage"]
    assert cfg["order_fraction"] * cfg["leverage"] == _pytest.approx(top)


def test_v3_tier_multiplier_bounded_and_scales_linearly(capsys):
    strategy = _CLS(_config())
    top = strategy._tier_multiplier(*strategy._sizing(6.0))
    mid = strategy._tier_multiplier(*strategy._sizing(5.0))
    low = strategy._tier_multiplier(*strategy._sizing(4.0))
    assert top == 1.0 and 0 < low < mid < 1.0
    cfg = _preset()["strategy"]
    assert mid == _pytest.approx(min(cfg["margin_pct"] * 1.2, cfg["max_margin_pct"])
                                 * min(cfg["std_leverage"] + 2, cfg["max_leverage"]) / 22.4)
    full = _size(_sizing_stub())
    _event(capsys)
    scaled = _size(_sizing_stub(), strategy_size_multiplier=low)
    event = _event(capsys)
    assert float(scaled) == _pytest.approx(float(full) * low, abs=0.01)
    assert event["context"]["target_notional"] == _pytest.approx(
        cfg["initial_capital"] * cfg["order_fraction"] * low)


def _stub(*, flat=True, pending=False, avg_px_open=100.0, entry_side=None, thesis=None,
          entry_leverage=4.0):
    calls = []
    state = {"flat": flat, "pending": pending,
             "positions": [] if flat else [_NS(avg_px_open=avg_px_open)]}
    cfg = _NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), log=_NS(info=lambda m: None),
        portfolio=_NS(is_flat=lambda i: state["flat"]),
        cache=_NS(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _signal_bars=[None] * 20, _trend_bars=[],
        _entry_price=None if entry_side is None else 99.0, _entry_side=entry_side,
        _entry_leverage=entry_leverage, _last_entry_ns=0, _exit_pending=False,
        _is_trend_bar=lambda bar: False, _is_signal_bar=lambda bar: True,
        _evaluate_thesis=lambda: thesis,
        _enter=lambda side, price, mult: calls.append(("enter", side, price, mult)),
    )
    for name in ("_manage_open_position", "_position_roe_pct", "_average_entry_price",
                 "_close_position", "_continue_exit", "_clear_entry_state", "_has_pending",
                 "_cooldown_clear", "_sizing", "_tier_multiplier"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _bar(close, ts=MIN):
    return _NS(close=_NS(as_double=lambda: close), ts_event=ts)


def test_v3_roe_stop_uses_actual_fill_and_latches_reduce_only_close():
    # Actual fill 100 (signal close 99): ROE stop -15 with tier leverage 4 -> price 96.25.
    stub, calls, _ = _stub(flat=False, entry_side=_Side.BUY)
    _CLS.on_bar(stub, _bar(96.26))
    assert calls == []
    _CLS.on_bar(stub, _bar(96.25, 2 * MIN))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_side is None


def test_v3_short_roe_stop():
    stub, calls, _ = _stub(flat=False, entry_side=_Side.SELL)
    _CLS.on_bar(stub, _bar(103.75))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_max_hold_closes_through_latch():
    stub, calls, _ = _stub(flat=False, entry_side=_Side.BUY)
    stub._last_entry_ns = 1
    _CLS.on_bar(stub, _bar(100.0, 1 + _preset()["strategy"]["max_hold_minutes"] * MIN))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_exit_latch_keeps_closing_and_blocks_entry_until_flat_without_pending():
    thesis = {"direction": "LONG", "score": 6.0}
    stub, calls, state = _stub(flat=False, thesis=thesis)
    stub._exit_pending = True
    _CLS.on_bar(stub, _bar(100.0, 500 * MIN))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    state.update(flat=True, positions=[], pending=True)
    _CLS.on_bar(stub, _bar(100.0, 501 * MIN))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _bar(100.0, 502 * MIN))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", _Side.BUY, 100.0, 1.0)
    assert stub._entry_leverage == _preset()["strategy"]["max_leverage"]


def test_v3_restart_open_position_without_entry_state_is_closed():
    stub, calls, _ = _stub(flat=False, entry_side=None)
    _CLS.on_bar(stub, _bar(100.0))
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_open_position_never_adds_and_pending_blocks_entry():
    stub, calls, _ = _stub(flat=False, entry_side=_Side.BUY, thesis={"direction": "LONG", "score": 6.0})
    _CLS.on_bar(stub, _bar(100.0, 500 * MIN))
    stub2, calls2, _ = _stub(pending=True, thesis={"direction": "LONG", "score": 6.0})
    _CLS.on_bar(stub2, _bar(100.0, 500 * MIN))
    stub3, calls3, _ = _stub(thesis={"direction": "SHORT", "score": 6.0})
    _CLS.on_bar(stub3, _bar(100.0, 500 * MIN))
    assert calls == [] and calls2 == [] and calls3 == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"margin_pct": 30.0},
    {"std_leverage": 5.0},
    {"stop_loss_roe_pct": 0.05},
    {"stop_loss_roe_pct": 300.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
