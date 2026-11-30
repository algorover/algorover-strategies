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

from strategies.kdj_trending_signals_ma import strategy as module
from strategies.kdj_trending_signals_ma.strategy import KdjTrendingSignalsMaConfig
from strategies.kdj_trending_signals_ma.strategy import KdjTrendingSignalsMa as S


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
    # Leverage below 1 is invalid, so double it (and the public cap) instead.
    double = _size(_sizing_stub(
        leverage=cfg["leverage"] * 2,
        max_equivalent_leverage=cfg["max_equivalent_leverage"] * 2,
    ))
    assert _event(capsys)["event"] == "order_sizing.approved"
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
        if isinstance(node, ast.Attribute) and node.attr in {"balance_total", "balance_free", "account_for_venue"}
    ]
    assert not readers, "strategy must not read account balance to size orders"


def _config(**overrides):
    return KdjTrendingSignalsMaConfig(**{**PRESET["strategy"], **overrides})


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0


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


def _bar(*, open_=100.0, high=100.2, low=99.8, close=100.0, volume=10.0, bar_type="bar"):
    return SimpleNamespace(
        bar_type=bar_type, open=_price(open_), high=_price(high), low=_price(low),
        close=_price(close), volume=_price(volume),
    )


def _flow_stub(*, side=1, avg=100.0, pending=False, pending_fn="_has_pending", **extra):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        signal_bar_type="bar",
        instrument=object(),
        _exit_pending=False,
        _pending_reversal=None,
        _last_close=None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
        **extra,
    )
    stub.state = {"side": side, "avg": avg, "pending": pending}
    stub.portfolio = SimpleNamespace(
        is_net_long=lambda ident: stub.state["side"] == 1,
        is_net_short=lambda ident: stub.state["side"] == -1,
    )
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] else None
    setattr(stub, pending_fn, lambda: stub.state["pending"])
    for name in ("_latch_risk_exit", "_stop_breached", "_current_side"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def test_stop_boundary_uses_scaled_comparison():
    stub, _ = _flow_stub()
    pct = PRESET["strategy"]["stop_loss_pct"]
    assert S._stop_breached(stub, 101.0, 100.0 - pct, 1) is True
    assert S._stop_breached(stub, 101.0, 100.0 - pct + 0.01, 1) is False
    assert S._stop_breached(stub, 100.0 + pct, 99.0, -1) is True
    assert S._stop_breached(stub, 100.0 + pct - 0.01, 99.0, -1) is False
    assert S._stop_breached(stub, 1e9, 0.0, 0) is False


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        signal_bar_type="bar",
        _pending_reversal="x",
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
    assert stub._pending_reversal is None


def test_invalid_stop_and_envelope_rejected():
    for overrides in (
        {"order_fraction": PRESET["strategy"]["max_total_exposure_fraction"] * 1.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ):
        with pytest.raises(ValueError):
            S(_config(**overrides))
def _stub(**kw):
    stub, calls = _flow_stub(
        pending_fn="_has_pending_orders",
        _update_indicators=Mock(return_value=(99.0, 100.0)),
        _current_ma=100.0,
        stoch=SimpleNamespace(initialized=True, value_k=90.0, value_d=90.0),
        _crosses=S._crosses,
        **kw,
    )
    stub._submit_entry = stub._enter
    stub._actions_for_state = MethodType(S._actions_for_state, stub)
    return stub, calls


def test_stop_breach_latches_reduce_only_close_until_flat():
    stub, calls = _stub(side=1, pending=True)
    S.on_bar(stub, _bar(low=94.0))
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
    S.on_position_closed(stub, None)
    stub._enter.assert_not_called()


def test_restart_with_untracked_position_is_protected_from_average_fill():
    stub, calls = _stub(side=-1, avg=100.0)
    S.on_bar(stub, _bar(high=105.0))
    assert calls == ["cancel", ("close", True)]


def test_reversal_closes_reduce_only_then_opens_only_when_flat():
    # J = 90 >= 80 and close crosses below SMA: short signal while long.
    stub, calls = _stub(side=1)
    stub._update_indicators.return_value = (101.0, 100.0)
    S.on_bar(stub, _bar(close=99.0))
    assert calls == [("close", True)]
    stub._enter.assert_not_called()
    assert stub._pending_reversal == module.OrderSide.SELL
    S.on_position_closed(stub, None)
    stub._enter.assert_not_called()
    stub.state["side"] = 0
    S.on_position_closed(stub, None)
    stub._enter.assert_called_once_with(module.OrderSide.SELL, 99.0)


def test_flat_entry_waits_for_pending_order():
    stub, _ = _stub(side=0, pending=True)
    stub._update_indicators.return_value = (101.0, 100.0)
    S.on_bar(stub, _bar(close=99.0))
    stub._enter.assert_not_called()
    stub.state["pending"] = False
    S.on_bar(stub, _bar(close=99.0))
    stub._enter.assert_called_once_with(module.OrderSide.SELL, 99.0)
