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

from strategies.dual_moving_average_reversal import strategy as module
from strategies.dual_moving_average_reversal.strategy import DualMovingAverageReversalConfig
from strategies.dual_moving_average_reversal.strategy import DualMovingAverageReversal as S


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
    return DualMovingAverageReversalConfig(**payload)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.001}, {"move_limit": 150.0}])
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


from nautilus_trader.model.enums import OrderSide


def _flow_stub(*, side=0, avg=100.0, pending=False):
    calls = []
    state = {"side": side, "pending": pending, "avg": avg}
    stub = SimpleNamespace(
        id="strategy",
        signal_bar_type="bar",
        instrument=object(),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST", "bar_type": "bar"}),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["side"] == 1,
            is_net_short=lambda ident: state["side"] == -1,
        ),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=state["avg"])] if state["side"] else [])),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
        _enter=Mock(),
        _has_pending=lambda: state["pending"],
        _exit_pending=False,
        _pending_entry=None,
        _last_close=None,
    )
    for name in ("_risk_exit_or_latch", "_stop_breached", "_average_entry",
                 "_latch_risk_exit", "_target"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, state


def _stop_bar(side):
    pct = PRESET["strategy"]["stop_loss_pct"]
    if side == 1:
        return _bar(low=100.0 * (100.0 - pct) / 100.0, high=100.0)
    return _bar(high=100.0 * (100.0 + pct) / 100.0, low=100.0)


@pytest.mark.parametrize("side", [1, -1])
def test_percent_stop_boundary_uses_actual_average_fill(side):
    stub, calls, state = _flow_stub(side=side)
    pct = PRESET["strategy"]["stop_loss_pct"]
    inside = _bar(low=100.0 * (100.0 - pct) / 100.0 + 0.01, high=100.0 * (100.0 + pct) / 100.0 - 0.01)
    assert stub._stop_breached(inside, is_long=side == 1, is_short=side == -1) is False
    assert stub._stop_breached(_stop_bar(side), is_long=side == 1, is_short=side == -1) is True
    assert stub._stop_breached(_bar(low=1.0, high=1e9), is_long=False, is_short=False) is False


@pytest.mark.parametrize("side", [1, -1])
def test_stop_breach_latches_reduce_only_close_until_flat(side):
    stub, calls, state = _flow_stub(side=side)
    assert stub._risk_exit_or_latch(_stop_bar(side)) is True
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    state["pending"] = True
    assert stub._risk_exit_or_latch(_bar()) is True
    assert calls[2:] == ["cancel", ("close", True)]
    state["side"] = 0
    assert stub._risk_exit_or_latch(_bar()) is True
    assert stub._exit_pending, "latch holds while a pending order remains"
    state["pending"] = False
    assert stub._risk_exit_or_latch(_bar()) is True
    assert not stub._exit_pending
    assert stub._risk_exit_or_latch(_bar()) is False
    stub._enter.assert_not_called()


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls, state = _flow_stub(side=1)
    stub._last_close = 100.0
    stub._target(OrderSide.SELL, 100.0, in_position=True)
    assert calls == ["cancel", ("close", True)]
    stub._enter.assert_not_called()
    assert stub._pending_entry == OrderSide.SELL
    S.on_position_closed(stub, None)  # old side still reported open: no opening
    stub._enter.assert_not_called()
    state["side"] = 0
    state["pending"] = True
    S.on_position_closed(stub, None)  # pending order: no opening
    stub._enter.assert_not_called()
    state["pending"] = False
    S.on_position_closed(stub, None)
    stub._enter.assert_called_once_with(OrderSide.SELL, 100.0)
    assert stub._pending_entry is None


def test_latched_exit_cancels_deferred_reversal():
    stub, calls, state = _flow_stub(side=1)
    stub._last_close = 100.0
    stub._target(OrderSide.SELL, 100.0, in_position=True)
    stub._risk_exit_or_latch(_stop_bar(1))
    state["side"] = 0
    S.on_position_closed(stub, None)
    stub._enter.assert_not_called()


def test_flat_entry_waits_for_pending_orders():
    stub, calls, state = _flow_stub(side=0, pending=True)
    stub._target(OrderSide.BUY, 100.0, in_position=False)
    stub._enter.assert_not_called()
    state["pending"] = False
    stub._target(OrderSide.BUY, 100.0, in_position=False)
    stub._enter.assert_called_once_with(OrderSide.BUY, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    stub, calls, state = _flow_stub(side=1)
    stub._pending_entry = OrderSide.SELL
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_entry is None


def test_exit_signal_with_opposite_entry_is_deferred_not_same_bar():
    stub, calls, state = _flow_stub(side=1)
    signals = module._Signals(enter_long=False, exit_long=True, enter_short=True, exit_short=False)
    stub._feed_bar = lambda bar: signals
    S.on_bar(stub, _bar())
    assert calls == ["cancel", ("close", True)]
    stub._enter.assert_not_called()
    assert stub._pending_entry == OrderSide.SELL


def test_plain_exit_closes_reduce_only_once():
    stub, calls, state = _flow_stub(side=-1)
    signals = module._Signals(enter_long=False, exit_long=False, enter_short=False, exit_short=True)
    stub._feed_bar = lambda bar: signals
    S.on_bar(stub, _bar())
    assert calls == [("close", True)]
    stub._enter.assert_not_called()
