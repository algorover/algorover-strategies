"""Hedgehog package tests (Strategy Refactor V3)."""
from strategies.hedgehog import Hedgehog, HedgehogConfig
from strategies.hedgehog.scoring import build_thesis, trend_structure


def test_trend_structure_and_thesis():
    lows = [100.0 + i for i in range(8)]
    highs = [101.0 + i for i in range(8)]
    assert trend_structure(lows, highs, 6)[0] == "BULLISH"
    thesis = build_thesis(lows, highs, lows, highs, lows, highs,
                          {"trend_lookback": 6, "min_score": 5.0, "strong_structure": 0.8})
    assert thesis is not None and thesis["direction"] == "LONG" and thesis["score"] == 8.0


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

from strategies.hedgehog import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Hedgehog
_CFG = _module.HedgehogConfig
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
    assert event["strategy_slug"] == "hedgehog"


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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.55)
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


def test_v3_research_preset_is_valid():
    cfg = {**_preset("research")["strategy"]}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    strategy = _CLS(_CFG(**cfg))
    assert strategy.config.order_fraction == 0.5 and strategy.config.allow_short is True


_BAR = _NS(high=_NS(as_double=lambda: 101.0), low=_NS(as_double=lambda: 99.0),
           close=_NS(as_double=lambda: 100.0), ts_event=0)


def _bar(high, low, close=100.0, ts=0):
    return _NS(high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), ts_event=ts)


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
          warm=True, entry_ns=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short, "pending": pending}
    cfg = _NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"]),
        cache=_NS(positions_open=lambda **kw: st["positions"],
                  orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _entry_ns=entry_ns,
        _trend_lows=[1.0] * (cfg.trend_lookback if warm else 0), _trend_highs=[], _signal_lows=[],
        _signal_highs=[], _daily_lows=[], _daily_highs=[],
        _is_trend_bar=lambda bar: False, _is_daily_bar=lambda bar: False,
        _is_signal_bar=lambda bar: True, _append_bar=lambda bar: None,
        clock=_NS(timestamp_ns=lambda: 0),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_has_pending", "_close_position", "_should_hard_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, st


def _run(stub, bar, thesis):
    with _patch.object(_module, "build_thesis", return_value=thesis):
        _CLS.on_bar(stub, bar)


def test_v3_long_stop_uses_actual_average_entry_and_latches():
    pct = _preset()["strategy"]["stop_loss_pct"]
    long_thesis = {"direction": "LONG"}
    stub, calls, st = _stub(long=True, avg_px_open=100.0)
    _run(stub, _bar(101.0, 100.0 - pct + 0.01), long_thesis)
    assert calls == []
    _run(stub, _bar(101.0, 100.0 - pct), long_thesis)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    st["long"] = False
    st["positions"] = []
    st["pending"] = True
    _run(stub, _bar(101.0, 99.0), long_thesis)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _run(stub, _bar(101.0, 99.0), long_thesis)
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_short_stop_when_shorts_enabled():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _run(stub, _bar(100.0 + pct, 99.0), {"direction": "SHORT"})
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _run(stub, _bar(201.0, 200.0 * (1 - pct / 100.0)), {"direction": "LONG"})
    assert ("close", _INSTRUMENT, True) in calls
    stub2, calls2, _ = _stub(long=True, open_positions=[], warm=False)
    _run(stub2, _bar(101.0, 99.0), None)
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_thesis_mismatch_and_timeout_close_through_latch_without_entry():
    stub, calls, _ = _stub(long=True)
    _run(stub, _bar(101.0, 99.0), {"direction": "SHORT"})
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    hours = _preset()["strategy"]["hard_timeout_hours"]
    stub2, calls2, _ = _stub(long=True, entry_ns=0)
    _run(stub2, _bar(101.0, 99.0, ts=hours * 3_600_000_000_000), {"direction": "LONG"})
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._entry_ns is None


def test_v3_no_add_or_reversal_while_in_position_or_pending():
    stub, calls, _ = _stub(long=True)
    _run(stub, _bar(101.0, 99.0), {"direction": "LONG"})
    stub2, calls2, _ = _stub(pending=True)
    _run(stub2, _bar(101.0, 99.0), {"direction": "LONG"})
    assert calls == [] and calls2 == []


def test_v3_short_entry_requires_allow_short():
    stub, calls, _ = _stub()
    _run(stub, _bar(101.0, 99.0), {"direction": "SHORT"})
    assert calls == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.7},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
