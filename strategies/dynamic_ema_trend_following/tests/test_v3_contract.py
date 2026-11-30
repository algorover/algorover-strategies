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

from strategies.dynamic_ema_trend_following import strategy as module
from strategies.dynamic_ema_trend_following.strategy import DynamicEmaTrendFollowingConfig
from strategies.dynamic_ema_trend_following.strategy import DynamicEmaTrendFollowing as S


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
    assert float(full) == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    double = _size(_sizing_stub(
        leverage=cfg["leverage"] * 2,
        max_equivalent_leverage=max(cfg["max_equivalent_leverage"], cfg["leverage"]) * 2,
    ))
    _event(capsys)
    assert float(double) == pytest.approx(float(full) * 2, abs=0.02)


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


def _config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DynamicEmaTrendFollowingConfig(**payload)


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    for venue in PRESET["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction


def test_manifest_declarations_match_preset_and_venues():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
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
            assert float(account["default_leverage"]) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, open=100.0, high=100.2, low=99.8, close=100.0, ts=0, bar_type=None):
    return SimpleNamespace(open=_price(open), high=_price(high), low=_price(low), close=_price(close),
                           ts_event=ts, ts_init=ts, bar_type=bar_type)


from nautilus_trader.model.enums import OrderSide


def test_atr_contract_count_is_a_bounded_size_multiplier(capsys):
    cfg = PRESET["strategy"]
    full = _size(_sizing_stub())
    _event(capsys)
    with patch.object(module, "account_exposure_snapshot", return_value=SimpleNamespace(
        current_equity=cfg["initial_capital"], current_gross_exposure=0.0,
        reserved_open_order_exposure=0.0,
    )):
        partial = S._quantity(_sizing_stub(), 100.0, module.size_multiplier(37, 50))
    _event(capsys)
    assert float(partial) == pytest.approx(float(full) * 37 / 50, abs=0.01)
    assert module.size_multiplier(80, 50) == 1.0
    assert module.size_multiplier(0, 50) == 0.0


def _flow_stub(*, side=1, pending=False, signals=(False, False), plan=True):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        signal_bar_type="bar",
        instrument=object(),
        _exit_pending=False,
        _pending_entry=None,
        _realized_net_profit=0.0,
        _atr=1.0,
        _exit_plan=module._ExitPlan(OrderSide.BUY if side >= 0 else OrderSide.SELL,
                                    90.0 if side >= 0 else 110.0, 130.0 if side >= 0 else 70.0,
                                    115.0 if side >= 0 else 85.0, 5.0) if plan else None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    stub.state = {"side": side, "pending": pending, "signals": signals}
    stub._update_indicators = lambda bar: stub.state["signals"]
    stub.portfolio = SimpleNamespace(
        is_net_long=lambda ident: stub.state["side"] > 0,
        is_net_short=lambda ident: stub.state["side"] < 0,
    )
    stub._has_position = lambda: stub.state["side"] != 0
    stub._has_pending = lambda: stub.state["pending"]
    for name in ("_latch_exit", "_reverse_and_enter"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


@pytest.mark.parametrize("side,bar", [(1, _bar(low=89.9, bar_type="bar")), (-1, _bar(high=110.1, bar_type="bar"))])
def test_atr_stop_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True)
    S.on_bar(stub, bar)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub.state["signals"] = (side < 0, side > 0)
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar(bar_type="bar"))
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar(bar_type="bar"))
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_position_without_exit_plan_fails_closed():
    stub, calls = _flow_stub(side=1, plan=False)
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls = _flow_stub(side=1, signals=(False, True))
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls == ["cancel", ("close", True)]
    stub._enter.assert_not_called()
    assert stub._pending_entry == (OrderSide.SELL, 100.0, 1.0)
    event = SimpleNamespace(realized_pnl=SimpleNamespace(as_double=lambda: -5.0))
    S.on_position_closed(stub, event)
    stub._enter.assert_not_called()
    stub.state["side"] = 0
    stub.state["pending"] = True
    S.on_position_closed(stub, event)
    stub._enter.assert_not_called()
    stub.state["pending"] = False
    S.on_position_closed(stub, event)
    stub._enter.assert_called_once_with(OrderSide.SELL, 100.0, 1.0)
    assert stub._pending_entry is None


def test_cumulative_loss_guard_blocks_pending_reversal():
    stub, calls = _flow_stub(side=0)
    stub._pending_entry = (OrderSide.BUY, 100.0, 1.0)
    event = SimpleNamespace(realized_pnl=SimpleNamespace(as_double=lambda: -1e9))
    S.on_position_closed(stub, event)
    stub._enter.assert_not_called()
    assert stub._pending_entry is None


def test_flat_entry_waits_for_pending_order():
    stub, calls = _flow_stub(side=0, pending=True, signals=(True, False), plan=False)
    S.on_bar(stub, _bar(bar_type="bar"))
    stub._enter.assert_not_called()
    stub.state["pending"] = False
    S.on_bar(stub, _bar(bar_type="bar"))
    stub._enter.assert_called_once_with(OrderSide.BUY, 100.0, 1.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        signal_bar_type="bar",
        _pending_entry=(OrderSide.BUY, 1.0, 1.0),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_entry is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.45},
        {"max_total_exposure_fraction": 1.5},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))
