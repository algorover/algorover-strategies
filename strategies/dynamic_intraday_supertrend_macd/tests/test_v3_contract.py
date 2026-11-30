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

from strategies.dynamic_intraday_supertrend_macd import strategy as module
from strategies.dynamic_intraday_supertrend_macd.strategy import DynamicIntradaySupertrendMacdConfig
from strategies.dynamic_intraday_supertrend_macd.strategy import DynamicIntradaySupertrendMacd as S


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
    return DynamicIntradaySupertrendMacdConfig(**{**PRESET["strategy"], **overrides})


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


def _flow_stub(*, side=1, avg=100.0, pending=False, signals=module.SignalDecision()):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST", "bar_type": "bar"}),
        signal_bar_type="bar",
        instrument=object(),
        _exit_pending=False,
        _pending_reversal=0,
        _last_close=None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _open=Mock(),
    )
    stub.state = {"side": side, "avg": avg, "pending": pending, "signals": signals}
    stub._advance = lambda bar, execute: S._execute(stub, stub.state["signals"], bar)
    stub.portfolio = SimpleNamespace(
        is_net_long=lambda ident: stub.state["side"] > 0,
        is_net_short=lambda ident: stub.state["side"] < 0,
        is_flat=lambda ident: stub.state["side"] == 0,
    )
    stub.cache = SimpleNamespace(positions_open=lambda **kw: (
        [SimpleNamespace(avg_px_open=stub.state["avg"])] if stub.state["side"] else []))
    stub._has_pending = lambda: stub.state["pending"]
    for name in ("_latch_risk_exit", "_stop_required", "_current_side", "_reverse_or_enter"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


@pytest.mark.parametrize("side,bar", [(1, _bar(low=89.99, bar_type="bar")), (-1, _bar(high=110.01, bar_type="bar"))])
def test_stop_breach_latches_reduce_only_close_until_flat(side, bar):
    stub, calls = _flow_stub(side=side, pending=True)
    S.on_bar(stub, bar)
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub.state["signals"] = module.SignalDecision(enter_long=True) if side < 0 else module.SignalDecision(close_long=True, enter_short=True)
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar(bar_type="bar"))
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar(bar_type="bar"))
    assert not stub._exit_pending
    stub._open.assert_not_called()


def test_stop_boundary_uses_actual_average_fill():
    assert module._stop_hit(1, 100.0, 101.0, 95.0, 5.0) is True
    assert module._stop_hit(1, 100.0, 101.0, 95.0 + 0.01, 5.0) is False
    assert module._stop_hit(-1, 100.0, 105.0, 99.0, 5.0) is True
    assert module._stop_hit(-1, 100.0, 105.0 - 0.01, 99.0, 5.0) is False
    assert module._stop_hit(1, None, 150.0, 150.0, 5.0) is True
    assert module._stop_hit(0, None, 1.0, 1.0, 5.0) is False


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    stub, calls = _flow_stub(side=1, signals=module.SignalDecision(close_long=True, enter_short=True))
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls == ["cancel", ("close", True)]
    stub._open.assert_not_called()
    assert stub._pending_reversal == -1
    S.on_position_closed(stub, None)
    stub._open.assert_not_called()
    stub.state["side"] = 0
    stub.state["pending"] = True
    S.on_position_closed(stub, None)
    stub._open.assert_not_called()
    stub.state["pending"] = False
    S.on_position_closed(stub, None)
    stub._open.assert_called_once_with(-1, 100.0)
    assert stub._pending_reversal == 0


def test_flat_entry_waits_for_pending_order():
    stub, calls = _flow_stub(side=0, pending=True, signals=module.SignalDecision(enter_long=True))
    S.on_bar(stub, _bar(bar_type="bar"))
    stub._open.assert_not_called()
    stub.state["pending"] = False
    S.on_bar(stub, _bar(bar_type="bar"))
    stub._open.assert_called_once_with(1, 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        signal_bar_type="bar",
        _pending_reversal=1,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_reversal == 0


def test_session_close_is_reduce_only_without_entry():
    stub, calls = _flow_stub(side=-1, signals=module.SignalDecision(close_all=True))
    S.on_bar(stub, _bar(bar_type="bar"))
    assert calls == [("close", True)]
    stub._open.assert_not_called()


def test_preset_budget_scales_after_equity_loss_and_retains_hard_cap(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    equity = cfg.initial_capital * 0.99
    quantity = _size(stub, equity=equity)
    assert quantity is not None
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["context"]["target_notional"] == pytest.approx(equity * cfg.leverage * cfg.order_fraction)
    assert _size(stub, equity=equity, gross=equity * cfg.max_equivalent_leverage) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.0005},
        {"macd_fast": 8, "macd_slow": 2},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))
