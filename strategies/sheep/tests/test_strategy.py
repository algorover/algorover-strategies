from __future__ import annotations

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy

from strategies.sheep.scoring import build_thesis
from strategies.sheep.scoring import stack_intact
from strategies.sheep.strategy import Sheep
from strategies.sheep.strategy import SheepConfig


_INPUTS = {"ema_fast": 2, "ema_slow": 3, "min_stacked_frames": 3, "min_score": 5.0}


def test_thesis_requires_all_stacks_and_both_spread_bonuses():
    rising = [100.0 * (1.10 ** i) for i in range(10)]
    thesis = build_thesis(rising, rising, rising, _INPUTS)
    assert thesis is not None and thesis["score"] == 5.0
    flat = [100.0] * 10
    assert build_thesis(rising, rising, flat, _INPUTS) is None
    assert stack_intact(rising, rising, rising, _INPUTS)
    assert not stack_intact(rising, flat, rising, _INPUTS)


def test_strategy_is_discoverable():
    descriptor = resolve_strategy("sheep", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Sheep
    assert descriptor.config_cls is SheepConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sheep import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Sheep
_CFG = _module.SheepConfig
_SLUG = "sheep"
_SIZER = "_position_quantity"
_LEGACY_NOTIONAL = 0.6
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"leverage": 0.5}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]
def _stub(*, side=0, pending=False, avg=100.0, thesis=True, ready=True):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=0, _entry_ns=None,
        _closes_15m=[], _closes_1h=[], _closes_4h=[0.0] * (cfg.ema_slow if ready else 0),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_average_entry", "_stop_hit", "_latch_exit", "_has_pending",
                 "_should_hard_exit", "_scoring_inputs", "_close_position"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._is_15m_bar = lambda bar: True
    stub._is_1h_bar = lambda bar: False
    stub._is_4h_bar = lambda bar: False
    stub._append_bar = lambda bar: None
    stub._enter = lambda order_side, price: calls.append(("enter", 1, price))
    stub._thesis = {"score": 5.0} if thesis else None
    return stub, calls, state


def _run(stub, bar, stacked=True):
    with _patch.object(_module, "build_thesis", return_value=stub._thesis), \
            _patch.object(_module, "stack_intact", return_value=stacked):
        _CLS.on_bar(stub, bar)


_IID = _config().instrument_id


def test_v3_flat_thesis_opens_through_sizing_path():
    stub, calls, _ = _stub()
    _run(stub, _market_bar())
    assert _orders(calls) == [("enter", 1, 100.0)]
    stub, calls, _ = _stub(pending=True)
    _run(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_stack_break_closes_reduce_only_without_entry():
    stub, calls, _ = _stub(side=1)
    _run(stub, _market_bar(), stacked=False)
    assert _orders(calls) == [("close", _IID, True)]


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _stub(side=1, avg=100.0)
    _run(stub, _market_bar(low=90.01, close=91.0))
    assert _orders(calls) == []
    _run(stub, _market_bar(low=90.0, close=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0, ready=False)
    assert stub._exit_pending is False and stub._entry_ns is None
    _run(stub, _market_bar(low=89.0, close=90.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=None, ready=False)
    _run(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _run(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", 1, 100.0)


def test_v3_research_preset_matches_default_managed_values():
    research = _json.loads((_PACKAGE / "configs/research.json").read_text())["strategy"]
    assert set(research) == set(_preset()["strategy"])
    _CLS(_config(**{k: v for k, v in research.items() if k not in ("instrument_id", "bar_type")}))
