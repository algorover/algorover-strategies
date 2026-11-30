"""Strategy Refactor V3 contract tests: managed sizing, exposure gate and risk exits."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_trend_trading_strategy import strategy as module
from strategies.dual_moving_average_crossover_trend_trading_strategy.strategy import DualMovingAverageCrossoverTrendTradingStrategy as S
from strategies.dual_moving_average_crossover_trend_trading_strategy.strategy import DualMovingAverageCrossoverTrendTradingStrategyConfig as Config

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
INSTRUMENT = "TEST-INSTRUMENT"
BAR = BarType.from_str(PRESET["strategy"]["bar_type"])


def _sizing_stub(**overrides):
    cfg = {**PRESET["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = PRESET["strategy"]
    one = _size(_sizing_stub(max_equivalent_leverage=100.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=cfg["leverage"] * 2, max_equivalent_leverage=100.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"] == module.STRATEGY_SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    cfg = SimpleNamespace(**PRESET["strategy"])
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}.get(kind)
    assert _size(_sizing_stub(), **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**PRESET["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    strategy = S(_config())
    c = strategy.config
    profile = MANIFEST["execution_profile"]
    for venue in PRESET["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    for variant in PRESET["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == c.leverage
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert 0 < c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in MANIFEST["parameter_definitions"]}
    assert set(definitions) == set(PRESET["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 1.2},
    {"order_fraction": PRESET["strategy"]["max_total_exposure_fraction"] * 1.01},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_ema_length": 20, "signal_ema_length": 20},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close),
                           open=_price(close if open_ is None else open_), volume=_price(1.0),
                           ts_event=1, ts_init=1)


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def _flow_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
               methods=(), **attrs):
    """Order-flow stub: records cancel/close/enter calls and exposes bound strategy methods."""
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, bar_type=BAR,
        instrument=SimpleNamespace(multiplier=1.0, price_increment=_price(0.01),
                                   make_qty=lambda raw, round_down=False: raw),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}),
        portfolio=SimpleNamespace(
            is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
            is_flat=lambda i: not (state["long"] or state["short"]),
            net_position=lambda i: 1 if state["long"] else (-1 if state["short"] else 0)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._has_pending = lambda: state["pending"]
    for name in ("_latch_exit", "_is_flat", "_entry_reference", *methods):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flow_stub(long=True)
    assert S._latch_exit(stub, True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert S._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert S._latch_exit(stub, False) is False and stub._exit_pending is False

LONG, SHORT, NONE = 1, -1, 0


def _stub(signal=NONE, **kwargs):
    stub, calls, state = _flow_stub(methods=("_stop_hit", "on_position_closed"), **kwargs)
    stub._advance = lambda *a, **k: signal
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    return stub, calls, state


def test_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    assert module._stop_breached(100.0, 101.0, 90.0, 10.0, is_long=True)
    assert not module._stop_breached(100.0, 101.0, 90.01, 10.0, is_long=True)
    assert module._stop_breached(100.0, 110.0, 99.0, 10.0, is_long=False)
    assert not module._stop_breached(100.0, 109.99, 99.0, 10.0, is_long=False)
    assert module._stop_breached(None, 101.0, 99.0, 10.0, is_long=True)


@pytest.mark.parametrize("side,bar", [("long", (101.0, 90.0, 95.0)), ("short", (110.0, 99.0, 105.0))])
def test_loss_exit_cancels_and_closes_reduce_only_then_latches(side, bar):
    stub, calls, _ = _stub(signal=SHORT if side == "long" else LONG,
                           long=side == "long", short=side == "short", stop_loss_pct=10.0)
    S.on_bar(stub, _bar(*bar))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_loss_exit_not_triggered_inside_threshold():
    stub, calls, _ = _stub(long=True)
    S.on_bar(stub, _bar(101.0, 90.01, 95.0))
    stub2, calls2, _ = _stub(short=True)
    S.on_bar(stub2, _bar(109.99, 99.0, 105.0))
    assert calls == [] and calls2 == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(signal=LONG, short=True)
    S.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"], state["short"] = [], False
    S.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _stub(signal=SHORT, long=True)
    S.on_bar(stub, _bar(102.0, 98.0, 99.0))
    S.on_position_closed(stub, _closed())  # position record still open
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(signal=SHORT, long=True)
    S.on_bar(stub2, _bar(102.0, 98.0, 99.0))
    state2["positions"], state2["pending"] = [], True
    S.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_opens_through_managed_entry():
    stub, calls, _ = _stub(signal=SHORT)
    S.on_bar(stub, _bar(102.0, 98.0, 99.0))
    assert calls == [("enter", OrderSide.SELL, 99.0)]


def test_same_side_signal_and_pending_orders_do_not_trade():
    stub, calls, _ = _stub(signal=LONG, long=True)
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _stub(signal=LONG, pending=True)
    S.on_bar(stub2, _bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_latched_exit_blocks_entry_until_flat_without_pending():
    stub, calls, state = _stub(signal=LONG, pending=True)
    stub._exit_pending = True
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    S.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
