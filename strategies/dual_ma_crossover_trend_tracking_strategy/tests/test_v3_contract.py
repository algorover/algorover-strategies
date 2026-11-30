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
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_crossover_trend_tracking_strategy import strategy as module
from strategies.dual_ma_crossover_trend_tracking_strategy.strategy import DualMaCrossoverTrendTracking as S
from strategies.dual_ma_crossover_trend_tracking_strategy.strategy import DualMaCrossoverTrendTrackingConfig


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
    full = _size(_sizing_stub(leverage=4.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    expected = cfg["initial_capital"] * 4.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    half = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    assert half == pytest.approx(full / 2, abs=0.01)
    base = _size(_sizing_stub())
    _event(capsys)
    assert base == pytest.approx(cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / 200.0, abs=0.01)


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
    return SimpleNamespace(open=_price(close), high=_price(high), low=_price(low), close=_price(close))


def _flow_stub(*, side="LONG", avg=100.0, pending=False, ready=True):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        instrument=SimpleNamespace(price_increment=_price(0.01)),
        fast_ema=SimpleNamespace(update_raw=lambda value: None, initialized=ready, value=10.0),
        slow_ema=SimpleNamespace(update_raw=lambda value: None, initialized=ready, value=10.0),
        previous_direction=True,
        trailing_extreme=None,
        entry_price=None,
        pending_entry_side=None,
        _exit_pending=False,
        _pending_reversal=None,
        _last_close=None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )
    stub.state = {"side": side, "avg": avg, "pending": pending}
    stub._position = lambda: stub.state["side"]
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] != "FLAT" else None
    stub._has_pending_orders = lambda: stub.state["pending"]
    for name in ("_latch_risk_exit", "_risk_exit_triggered", "_switch_to"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


@pytest.mark.parametrize("side,bar", [("LONG", _bar(low=97.99)), ("SHORT", _bar(high=102.01))])
def test_stop_breach_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True)
    S._process_bar(stub, bar, trade=True)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    # Next bar no longer breaches and an order is still pending: still closing, no entry.
    S._process_bar(stub, _bar(), trade=True)
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = "FLAT"
    S._process_bar(stub, _bar(), trade=True)
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    with patch.object(module, "crossover_action", return_value=("LONG", True)):
        S._process_bar(stub, _bar(), trade=True)
    assert not stub._exit_pending
    stub._submit_entry.assert_not_called()


def test_stop_uses_actual_average_fill_in_ticks():
    stub, _ = _flow_stub(side="LONG", avg=100.0)
    assert S._risk_exit_triggered(stub, _bar(low=98.01)) is False
    assert S._risk_exit_triggered(stub, _bar(low=98.0)) is True
    stub.state["side"] = "FLAT"
    assert S._risk_exit_triggered(stub, _bar(low=50.0)) is False


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls = _flow_stub(side="LONG")
    with patch.object(module, "crossover_action", return_value=("SHORT", False)):
        S._process_bar(stub, _bar(), trade=True)
    assert calls == [("close", True)]
    stub._submit_entry.assert_not_called()
    assert stub._pending_reversal == OrderSide.SELL
    S.on_position_closed(stub, None)  # old side still reported open
    stub._submit_entry.assert_not_called()
    stub.state["side"] = "FLAT"
    S.on_position_closed(stub, None)
    stub._submit_entry.assert_called_once_with(OrderSide.SELL, 100.0)
    assert stub._pending_reversal is None


def test_flat_entry_waits_for_pending_order():
    stub, _ = _flow_stub(side="FLAT", pending=True)
    with patch.object(module, "crossover_action", return_value=("LONG", True)):
        S._process_bar(stub, _bar(), trade=True)
        stub._submit_entry.assert_not_called()
        stub.state["pending"] = False
        S._process_bar(stub, _bar(), trade=True)
    stub._submit_entry.assert_called_once_with(OrderSide.BUY, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        _pending_reversal=OrderSide.BUY,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_reversal is None


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMaCrossoverTrendTrackingConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.03, "max_total_exposure_fraction": 0.018},
        {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
        {"fast_length": 30, "slow_length": 21},
        {"take_profit_ticks": -1},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_zero_stop_ticks_rejected():
    with pytest.raises(ValueError):
        S(_config(stop_loss_ticks=0))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert "order_quantity" not in PRESET["strategy"]


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] >= 1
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
