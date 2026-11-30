"""Strategy Refactor V3 contract tests for dynamic_momentum_rsi."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_momentum_rsi import strategy as module
from strategies.dynamic_momentum_rsi.strategy import DynamicMomentumRsi as S
from strategies.dynamic_momentum_rsi.strategy import DynamicMomentumRsiConfig as C

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dynamic-momentum-rsi"


def preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def sizing_stub(**overrides):
    cfg = {**preset()["strategy"], **overrides}
    return NS(config=NS(**cfg), portfolio=object(), cache=object(),
              instrument=NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                            make_qty=lambda raw, round_down: int(raw * 100) / 100))


def size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = NS(current_equity=equity or stub.config.initial_capital,
                  current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = preset()["strategy"]
    one = size(sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    ev = event(capsys)
    two = size(sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert ev["event"] == "order_sizing.approved"
    assert ev["strategy_slug"] == SLUG == manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert size(stub, **kwargs) is None
    ev = event(capsys)
    assert ev["event"] == "order_sizing.rejected"
    assert ev["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert ev["error"]["effect"] == "known_no_effect"
    assert ev["error"]["retry_safe"] is False
    assert ev["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def v3_config(**overrides):
    cfg = {**preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return C(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.7}, {"max_total_exposure_fraction": 1.5},
    {"min_rsi_length": 60},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    data = preset()
    cfg = S(v3_config()).config
    venue = next(iter(data["backtest"]["venues"].values()))
    man = manifest()
    profile = man["execution_profile"]
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    # Former notional_fraction 0.5 maps to leverage x order_fraction.
    assert cfg.leverage * cfg.order_fraction == pytest.approx(0.5)
    definitions = {d["name"]: d for d in man["parameter_definitions"]}
    assert set(definitions) == set(data["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in man["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


BAR_TYPE = BarType.from_str(preset()["strategy"]["bar_type"])
INSTRUMENT = preset()["strategy"]["instrument_id"]


def px(value):
    return NS(as_double=lambda: value)


def bar(high, low, close):
    return NS(bar_type=BAR_TYPE, high=px(high), low=px(low), close=px(close))


def order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = NS(
        id="S-1", instrument=object(),
        config=NS(**{**preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}),
        portfolio=NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_required", "_latch_exit", "_is_flat", "_route", "_guard"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, state


def test_stop_boundary_scales_with_pct():
    assert module._stop_breached(100.0, 101.0, 95.0, 5.0, is_long=True)
    assert not module._stop_breached(100.0, 101.0, 95.01, 5.0, is_long=True)


def test_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    assert module._stop_breached(100.0, 101.0, 90.0, 10.0, is_long=True)
    assert not module._stop_breached(100.0, 101.0, 90.01, 10.0, is_long=True)
    assert module._stop_breached(100.0, 110.0, 99.0, 10.0, is_long=False)
    assert not module._stop_breached(100.0, 109.99, 99.0, 10.0, is_long=False)
    assert module._stop_breached(None, 101.0, 99.0, 10.0, is_long=True)


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = order_stub(long=True)
    assert S._latch_exit(stub, True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["pending"] = True
    assert S._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert S._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = order_stub(short=True)
    stub._route(OrderSide.BUY, 101.0, is_long=False, is_short=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    S.on_position_closed(stub, NS(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = order_stub(long=True)
    stub._route(OrderSide.SELL, 99.0, is_long=True, is_short=False)
    S.on_position_closed(stub, NS(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = order_stub(long=True)
    stub2._route(OrderSide.SELL, 99.0, is_long=True, is_short=False)
    state2["positions"], state2["pending"] = [], True
    S.on_position_closed(stub2, NS(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_or_pending_does_not_trade():
    stub, calls, _ = order_stub(long=True)
    stub._route(OrderSide.BUY, 100.0, is_long=True, is_short=False)
    stub2, calls2, _ = order_stub(pending=True)
    stub2._route(OrderSide.BUY, 100.0, is_long=False, is_short=False)
    assert calls == [] and calls2 == []


def test_stop_guard_cancels_closes_and_blocks():
    stub, calls, _ = order_stub(long=True)
    stub._deferred_entry = (OrderSide.SELL, 95.0)
    assert stub._guard(bar(101.0, 90.0, 95.0))[0] is True
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    short, short_calls, _ = order_stub(short=True)
    assert short._guard(bar(104.99, 99.0, 102.0)) == (False, False, True)
    assert short._guard(bar(105.0, 99.0, 102.0))[0] is True
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = order_stub(long=True, open_positions=[])
    assert stub._guard(bar(101.0, 99.0, 100.0))[0] is True
    assert ("close", INSTRUMENT, True) in calls


def signal_stub(direction, **kw):
    stub, calls, state = order_stub(**kw)
    signals = (direction == 1, direction == -1)
    stub.signal_bar_type = BAR_TYPE
    stub._signal = NS(update=lambda close: signals)
    return stub, calls, state


def test_on_bar_enters_when_flat_and_defers_reversal():
    stub, calls, _ = signal_stub(1)
    S.on_bar(stub, bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2, _ = signal_stub(-1, long=True)
    S.on_bar(stub2, bar(101.0, 99.0, 100.0))
    assert calls2 == [("close", INSTRUMENT, True)]
    assert stub2._deferred_entry == (OrderSide.SELL, 100.0)


def test_on_bar_stop_latches_without_entry():
    stub, calls, _ = signal_stub(-1, long=True)
    S.on_bar(stub, bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None and stub._exit_pending is True
