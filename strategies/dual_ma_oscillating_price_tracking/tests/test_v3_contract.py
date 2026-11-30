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

from strategies.dual_ma_oscillating_price_tracking import strategy as module
from strategies.dual_ma_oscillating_price_tracking.strategy import DualMaOscillatingPriceTracking as S
from strategies.dual_ma_oscillating_price_tracking.strategy import DualMaOscillatingPriceTrackingConfig
from strategies.dual_ma_oscillating_price_tracking.strategy import EntryDirection
from strategies.dual_ma_oscillating_price_tracking.strategy import SignalDecision
from strategies.dual_ma_oscillating_price_tracking.strategy import SourceSignalState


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
    full = _size(_sizing_stub())
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    half = _size(_sizing_stub(leverage=cfg["leverage"] / 2))
    _event(capsys)
    assert half == pytest.approx(full / 2, abs=0.01)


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
        if isinstance(node, ast.Attribute) and node.attr in {"balance_total", "balance_free", "account_for_venue"}
    ]
    assert not readers, "strategy must not read account balance to size orders"


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, high=100.2, low=99.8, close=100.0):
    return SimpleNamespace(bar_type="bar", open=_price(close), high=_price(high), low=_price(low), close=_price(close))


def _flow_stub(*, side=1, avg=100.0, pending=False, decision=None):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        instrument=object(),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST", "bar_type": "bar"}),
        _exit_pending=False,
        _pending_reversal=None,
        _last_close=None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )
    stub.state = {"side": side, "avg": avg, "pending": pending, "decision": decision or SignalDecision()}
    stub._update_state = lambda bar: stub.state["decision"]
    stub._current_side = lambda: stub.state["side"]
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] else None
    stub._has_pending_orders = lambda: stub.state["pending"]
    for name in ("_latch_risk_exit", "_percent_stop_breached", "_close_position"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


@pytest.mark.parametrize("side,bar", [(1, _bar(low=95.0)), (-1, _bar(high=105.0))])
def test_percent_stop_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True,
                             decision=SignalDecision(entry=EntryDirection.LONG))
    S.on_bar(stub, bar)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    S.on_bar(stub, _bar())
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    stub._submit_entry.assert_not_called()


def test_percent_stop_boundary_uses_actual_average_fill():
    stub, _ = _flow_stub(side=1, avg=100.0)
    assert S._percent_stop_breached(stub, _bar(low=95.01), 1) is False
    assert S._percent_stop_breached(stub, _bar(low=95.0), 1) is True
    assert S._percent_stop_breached(stub, _bar(high=104.99), -1) is False
    assert S._percent_stop_breached(stub, _bar(high=105.0), -1) is True
    assert S._percent_stop_breached(stub, _bar(low=1.0), 0) is False


def test_source_long_range_stop_uses_latch():
    stub, calls = _flow_stub(side=1, decision=SignalDecision(close_long=True, close_short=True, stop_triggered=True))
    S.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_source_state_reports_long_stop_trigger():
    state = SourceSignalState(
        coloured_period=18, medium_period=55, supertrend_factor=3.618, supertrend_period=5,
        chaikin_length=10, chaikin_roc_length=12, chaikin_threshold=3.5, rsi_period=11,
        overbought=70.0, oversold=30.0, long_take_profit_rsi=63.8, short_take_profit_rsi=36.2,
        stop_fraction=0.7,
    )
    state.entry_value_up = 100.0
    state.stop_up = 99.0
    decision = state.update(100.0, 100.0, 98.0, 99.5)
    assert decision.stop_triggered and decision.close_long


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls = _flow_stub(side=1, decision=SignalDecision(entry=EntryDirection.SHORT))
    S.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)]
    stub._submit_entry.assert_not_called()
    assert stub._pending_reversal is EntryDirection.SHORT
    S.on_position_closed(stub, None)  # old side still open
    stub._submit_entry.assert_not_called()
    stub.state["side"] = 0
    S.on_position_closed(stub, None)
    stub._submit_entry.assert_called_once_with(EntryDirection.SHORT, 100.0)
    assert stub._pending_reversal is None


def test_flat_entry_submits_directly():
    stub, calls = _flow_stub(side=0, decision=SignalDecision(entry=EntryDirection.LONG))
    S.on_bar(stub, _bar())
    assert calls == []
    stub._submit_entry.assert_called_once_with(EntryDirection.LONG, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        _pending_reversal=EntryDirection.LONG,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    stub._close_position = MethodType(S._close_position, stub)
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_reversal is None


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMaOscillatingPriceTrackingConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.1, "max_total_exposure_fraction": 0.077},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.0},
        {"stop_loss_pct": 0.05},
        {"oversold": 80.0},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert "quantity" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    leverage = PRESET["strategy"]["leverage"]
    profile = MANIFEST["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account["default_leverage"]) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
