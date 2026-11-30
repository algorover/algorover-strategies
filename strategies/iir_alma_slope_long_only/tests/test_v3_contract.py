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

from strategies.iir_alma_slope_long_only import strategy as module
from strategies.iir_alma_slope_long_only.strategy import IirAlmaSlopeLongOnly as S
from strategies.iir_alma_slope_long_only.strategy import IirAlmaSlopeLongOnlyConfig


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
            multiplier=2.0, min_quantity=0.01, min_notional=1.0,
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
        result = S._qty(stub, price)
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
    # Double leverage (the public equivalent-leverage cap raised to match) doubles the target.
    double = _size(_sizing_stub(leverage=cfg["leverage"] * 2,
                                max_equivalent_leverage=cfg["max_equivalent_leverage"] * 2))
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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    required = {"current_equity", "current_gross_exposure",
                "reserved_open_order_exposure", "max_equivalent_leverage"}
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


def _flow_stub(*, side=1, avg=100.0, pending=False):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        instrument=object(),
        signal_bar_type="bar",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    stub.state = {"side": side, "avg": avg, "pending": pending}
    stub._current_side = lambda: stub.state["side"]
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] else None
    stub._has_pending = lambda: stub.state["pending"]
    stub.portfolio = SimpleNamespace(is_net_long=lambda ident: stub.state["side"] == 1)
    for name in ("_latch_exit", "_risk_exit_required"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def _drive(stub, bar, *, entry=False, close_signal=False):
    state = module._SignalState(enter_long=entry, close_long=close_signal, ready=True)
    S._process(stub, bar, state)


def test_stop_breach_latches_reduce_only_close_until_flat():
    stub, calls = _flow_stub(side=1, pending=True)
    _drive(stub, _bar(low=90.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    _drive(stub, _bar(high=100.1, low=99.9))
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    _drive(stub, _bar(), entry=True)
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    _drive(stub, _bar(), entry=True)
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_stop_boundary_and_restart_uses_average_fill():
    # A position without any recorded stop state (restart) is protected from avg_px_open.
    stub, _ = _flow_stub(side=1, avg=100.0)
    pct = PRESET["strategy"]["stop_loss_pct"]
    assert S._risk_exit_required(stub, _bar(low=100.0 - pct + 0.01)) is False
    assert S._risk_exit_required(stub, _bar(low=100.0 - pct)) is True
    stub.state["side"] = 0
    assert S._risk_exit_required(stub, _bar(low=1.0)) is False


def test_open_position_without_average_fill_is_closed():
    stub, calls = _flow_stub(side=1, avg=None)
    _drive(stub, _bar())
    assert calls == ["cancel", ("close", True)]


def test_signal_exit_is_reduce_only_and_entry_waits_for_flat_without_pending():
    stub, calls = _flow_stub(side=1)
    _drive(stub, _bar(), close_signal=True)
    assert calls == [("close", True)]
    stub._enter.assert_not_called()
    stub, calls = _flow_stub(side=0, pending=True)
    _drive(stub, _bar(), entry=True)
    stub._enter.assert_not_called()
    stub.state["pending"] = False
    _drive(stub, _bar(), entry=True)
    assert stub._enter.call_count == 1


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        signal_bar_type="bar",
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


def _config(**overrides):
    return IirAlmaSlopeLongOnlyConfig(**{**PRESET["strategy"], **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.36},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert "notional_fraction" not in PRESET["strategy"]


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
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account.get("default_leverage", 1.0)) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
