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
from nautilus_trader.model.enums import OrderSide

from strategies.dual_indicator_oscillation import strategy as module
from strategies.dual_indicator_oscillation.strategy import DualIndicatorOscillation as S
from strategies.dual_indicator_oscillation.strategy import DualIndicatorOscillationConfig


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**PRESET["strategy"], **overrides}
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
    assert full == pytest.approx(expected, abs=0.01)
    # Leverage below 1 is invalid; double it and let the public cap follow.
    double = _size(_sizing_stub(leverage=cfg["leverage"] * 2,
                                max_equivalent_leverage=cfg["leverage"] * 2))
    _event(capsys)
    assert double == pytest.approx(full * 2, abs=0.02)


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
    assert not readers


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, high=100.2, low=99.8, close=100.0):
    return SimpleNamespace(bar_type="bar", high=_price(high), low=_price(low), close=_price(close))


def _flow_stub(*, side=1, pending=False, ready=True, avg=None):
    calls = []
    state = {"side": side, "pending": pending, "avg": avg}
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST", "bar_type": "bar"}),
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["side"] == 1,
            is_net_short=lambda ident: state["side"] == -1,
        ),
        reference_close=100.0,
        _exit_pending=False,
        _pending_entry=None,
        _last_close=None,
        _update_indicator=lambda bar: (10.0, 10.0, 10.0) if ready else (None, None, None),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
        cache=SimpleNamespace(
            positions_open=lambda instrument_id, strategy_id: (
                [SimpleNamespace(avg_px_open=state["avg"])]
                if state["side"] and state["avg"] is not None else []
            ),
        ),
    )
    stub.state = state
    stub._latch_exit = MethodType(S._latch_exit, stub)
    stub._risk_stop_breached = MethodType(S._risk_stop_breached, stub)
    return stub, calls


@pytest.mark.parametrize("side,bar", [(1, _bar(low=99.0 - 100.0)), (-1, _bar(high=201.0))])
def test_stop_touch_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True, ready=False)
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


@pytest.mark.parametrize(
    "side,safe,breach",
    [
        (1, _bar(high=95.0, low=90.01, close=94.0), _bar(high=95.0, low=90.0, close=94.0)),
        (-1, _bar(high=109.99, low=105.0, close=106.0), _bar(high=110.0, low=105.0, close=106.0)),
    ],
)
def test_entry_price_risk_stop_latches_until_flat(side, safe, breach):
    # avg fill 100, default risk_stop_pct 10; close-relative exit disabled by a far reference.
    stub, calls = _flow_stub(side=side, avg=100.0, ready=False)
    stub.config.stop_loss = stub.config.take_profit = 1e9
    S.on_bar(stub, safe)
    assert calls == [] and not stub._exit_pending
    stub.reference_close = 100.0
    stub.state["pending"] = True
    S.on_bar(stub, breach)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub.state["side"] = 0
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    stub._submit_entry.assert_not_called()


def test_risk_stop_is_declared_with_positive_bounds():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions["risk_stop_pct"]["constraints"] == {"minimum": 0.1, "exclusive_maximum": 100}
    assert PRESET["strategy"]["risk_stop_pct"] == 10.0
    exits = [c for c in MANIFEST["risk_controls"] if c["kind"] == "risk_exit" and c.get("loss_exit")]
    assert any("risk_stop_pct" in c["trigger"] for c in exits)


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls = _flow_stub(side=1)
    with patch.object(module, "select_entry_signal", return_value=-1):
        S.on_bar(stub, _bar())
    assert calls == [("close", True)]
    stub._submit_entry.assert_not_called()
    assert stub._pending_entry == OrderSide.SELL
    S.on_position_closed(stub, None)
    stub._submit_entry.assert_not_called()
    stub.state["side"] = 0
    S.on_position_closed(stub, None)
    stub._submit_entry.assert_called_once_with(OrderSide.SELL, 100.0)
    assert stub._pending_entry is None


def test_flat_entry_waits_for_pending_order():
    stub, _ = _flow_stub(side=0, pending=True)
    with patch.object(module, "select_entry_signal", return_value=1):
        S.on_bar(stub, _bar())
        stub._submit_entry.assert_not_called()
        stub.state["pending"] = False
        S.on_bar(stub, _bar())
    stub._submit_entry.assert_called_once_with(OrderSide.BUY, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        _pending_entry=OrderSide.BUY,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_entry is None


def _config(**overrides):
    return DualIndicatorOscillationConfig(**{**PRESET["strategy"], **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.8, "max_total_exposure_fraction": 0.77},
        {"max_total_exposure_fraction": 1.5},
        {"oversold": 80.0, "overbought": 20.0},
        {"risk_stop_pct": 0.05},
        {"risk_stop_pct": 100.0},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert "trade_size" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["stop_loss"]["constraints"]["exclusive_minimum"] == 0
    leverage = PRESET["strategy"]["leverage"]
    profile = MANIFEST["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["shorting_supported"] and MANIFEST["taxonomy"]["directionality"] == "long_short"
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account["default_leverage"]) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
