"""Strategy Refactor V3 contract tests: managed sizing, exposure gate and risk exit."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_pressure_rebound import strategy as module
from strategies.dual_moving_average_pressure_rebound.strategy import DualMovingAveragePressureReboundConfig
from strategies.dual_moving_average_pressure_rebound.strategy import DualMovingAveragePressureRebound as S


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = dict(PRESET["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else stub.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._quantity(stub, price)
    reader.assert_called_once_with(
        stub.portfolio, stub.cache, [stub.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys):
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_approval_is_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = PRESET["strategy"]
    full = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    expected = cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    base = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=1.0))
    _event(capsys)
    assert base == pytest.approx(full / 2, abs=0.01)
    preset = _size(_sizing_stub())
    _event(capsys)
    assert preset == pytest.approx(
        cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / 200.0, abs=0.01,
    )


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_opening_rejected_when_exposure_cap_exceeded(kind, capsys):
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
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    required = {
        "current_equity", "current_gross_exposure",
        "reserved_open_order_exposure", "max_equivalent_leverage",
    }
    for call in calls:
        assert required <= {keyword.arg for keyword in call.keywords}
    readers = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in {"balance_total", "balance_free", "account_for_venue"}
    ]
    assert not readers, "strategy must not read account balance to size orders"


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMovingAveragePressureReboundConfig(**payload)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.001}, {"rsi_threshold": 150.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    venue = next(iter(PRESET["backtest"]["venues"].values()))
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    for legacy in ("notional_fraction", "order_quantity", "trade_size", "trade_quantity", "quantity"):
        assert legacy not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for item in definitions.values():
        assert item["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    leverage = PRESET["strategy"]["leverage"]
    profile = MANIFEST["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account.get("default_leverage", 1.0)) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, open_=100.0, high=100.2, low=99.8, close=100.0, bar_type="bar", ts=10**19):
    return SimpleNamespace(
        open=_price(open_), high=_price(high), low=_price(low), close=_price(close),
        bar_type=bar_type, ts_event=ts,
    )


def test_fill_submits_reduce_only_stop_from_actual_average_fill():
    submitted = []
    factory = SimpleNamespace(
        stop_market=lambda **kw: ("stop", kw),
        limit=lambda **kw: ("limit", kw),
    )
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        instrument=SimpleNamespace(make_price=lambda value: round(value, 6)),
        order_factory=factory,
        submit_order=submitted.append,
    )
    for name in ("_submit_protection", "_stop_level"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    event = SimpleNamespace(instrument_id="TEST", avg_px_open=200.0, quantity=3.0)
    S.on_position_opened(stub, event)
    (stop_kind, stop), (limit_kind, target) = submitted
    assert stop_kind == "stop" and stop["reduce_only"] is True and stop["quantity"] == 3.0
    pct = PRESET["strategy"]["stop_loss_pct"]
    assert stop["trigger_price"] == pytest.approx(200.0 * (100.0 - pct) / 100.0)
    assert limit_kind == "limit" and target["reduce_only"] is True


def _flow_stub(*, flat=True, long=False, pending=False):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        signal_bar_type="bar",
        instrument=object(),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
        _enter=Mock(),
        _has_pending=lambda: pending,
        _ensure_protection=lambda close: False,
    )
    return stub, calls


def _order(kind, *, reduce_only=True):
    from nautilus_trader.model.enums import OrderSide, OrderType
    return SimpleNamespace(order_type=getattr(OrderType, kind), side=OrderSide.SELL,
                           is_reduce_only=reduce_only)


def _restart_stub(*, record=True, avg=100.0, orders=()):
    calls, submitted = [], []
    state = {"flat": False, "pending": False}
    position = SimpleNamespace(avg_px_open=avg, quantity=2.0)
    stub = SimpleNamespace(
        id="strategy", signal_bar_type="bar", _exit_pending=False,
        instrument=SimpleNamespace(make_price=lambda value: round(value, 6)),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"], is_net_long=lambda i: not state["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [position] if record else [],
                              orders_open=lambda **kw: list(orders), orders_inflight=lambda **kw: []),
        order_factory=SimpleNamespace(stop_market=lambda **kw: ("stop", kw), limit=lambda **kw: ("limit", kw)),
        submit_order=submitted.append,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _advance=lambda bar, trade: (True, False),
        _has_pending=lambda: state["pending"],
        _enter=Mock(),
    )
    for name in ("_ensure_protection", "_submit_protection", "_stop_level", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, submitted, state


def test_restart_missing_resting_stop_is_resubmitted_reduce_only_from_avg_px_open():
    stub, calls, submitted, _ = _restart_stub(orders=[_order("LIMIT")])
    S.on_bar(stub, _bar(close=100.0))
    assert calls == [] and len(submitted) == 1
    kind, stop = submitted[0]
    pct = PRESET["strategy"]["stop_loss_pct"]
    assert kind == "stop" and stop["reduce_only"] is True and stop["quantity"] == 2.0
    assert stop["trigger_price"] == pytest.approx(100.0 * (100.0 - pct) / 100.0)
    stub2, _, submitted2, _ = _restart_stub(orders=[_order("STOP_MARKET"), _order("LIMIT")])
    S.on_bar(stub2, _bar(close=100.0))
    assert submitted2 == []


@pytest.mark.parametrize("case", ["no_record", "through_stop"])
def test_restart_without_record_or_through_stop_latch_closes_without_entry(case):
    stub, calls, submitted, state = _restart_stub(record=case != "no_record")
    close = 50.0 if case == "through_stop" else 100.0
    S.on_bar(stub, _bar(close=close, low=close))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending and submitted == []
    state["flat"], state["pending"] = True, True
    S.on_bar(stub, _bar())
    assert stub._exit_pending
    state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    assert stub._enter.call_count == 1  # only after the latch released on a flat account


def test_entry_waits_for_pending_orders_and_exit_closes_reduce_only():
    stub, calls = _flow_stub(pending=True)
    stub._advance = lambda bar, trade: (True, False)
    S.on_bar(stub, _bar())
    stub._enter.assert_not_called()
    stub._has_pending = lambda: False
    S.on_bar(stub, _bar())
    stub._enter.assert_called_once_with(100.0)
    stub._advance = lambda bar, trade: (False, True)
    S.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)]


def test_shutdown_cancels_and_closes_reduce_only():
    stub, calls = _flow_stub()
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
