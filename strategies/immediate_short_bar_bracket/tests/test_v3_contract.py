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

from strategies.immediate_short_bar_bracket import strategy as module
from strategies.immediate_short_bar_bracket.strategy import ImmediateShortBarBracket as S
from strategies.immediate_short_bar_bracket.strategy import ImmediateShortBarBracketConfig
from strategies.immediate_short_bar_bracket.strategy import risk_size_multiplier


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0, multiplier=1.0):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else stub.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = S._qty(stub, price, multiplier)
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
    double = _size(_sizing_stub(leverage=cfg["leverage"] * 2,
                                max_equivalent_leverage=cfg["max_equivalent_leverage"] * 2))
    _event(capsys)
    assert double == pytest.approx(full * 2, abs=0.02)


def test_risk_multiplier_preserves_legacy_notional_and_is_bounded(capsys):
    cfg = PRESET["strategy"]
    assert risk_size_multiplier(cfg["risk_per_trade_pct"], cfg["stop_loss_pct"], cfg["order_fraction"]) == pytest.approx(1.0)
    assert risk_size_multiplier(50.0, 1.0, cfg["order_fraction"]) == 1.0
    assert risk_size_multiplier(0.5, 5.0, cfg["order_fraction"]) == pytest.approx(0.5)
    half = _size(_sizing_stub(), multiplier=0.5)
    _event(capsys)
    assert half == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] * 0.5 / 200.0, abs=0.01)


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


def _bar(close):
    return SimpleNamespace(bar_type="bar", close=SimpleNamespace(as_double=lambda: close))


def _flow_stub(*, short=False, long=False, avg=100.0, pending=False):
    calls = []
    cfg = {**PRESET["strategy"], "instrument_id": "TEST"}
    stub = SimpleNamespace(
        id="strategy",
        instrument=object(),
        signal_bar_type="bar",
        config=SimpleNamespace(**cfg),
        _bar_index=0,
        _short_end_bar=0,
        _entry_price=0.0,
        _in_short=False,
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _qty=Mock(return_value=1.0),
        submit_order=Mock(),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    stub.state = {"short": short, "long": long, "avg": avg, "pending": pending}
    stub.portfolio = SimpleNamespace(
        is_net_short=lambda ident: stub.state["short"],
        is_net_long=lambda ident: stub.state["long"],
    )
    stub._average_entry = lambda: stub.state["avg"] if (stub.state["short"] or stub.state["long"]) else None
    stub._has_pending = lambda: stub.state["pending"]
    for name in ("_advance", "_adopt_open_short", "_stop_required", "_latch_risk_exit", "_enter_short"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def test_flat_bar_enters_short_through_managed_sizing():
    stub, calls = _flow_stub()
    S.on_bar(stub, _bar(100.0))
    stub._qty.assert_called_once_with(100.0, 1.0)
    order = stub.submit_order.call_args.args[0]
    assert order["reduce_only"] is False
    assert stub._in_short and stub._entry_price == 100.0


def test_sizing_rejection_leaves_state_flat():
    stub, _ = _flow_stub()
    stub._qty.return_value = None
    S.on_bar(stub, _bar(100.0))
    stub.submit_order.assert_not_called()
    assert not stub._in_short


def test_stop_breach_latches_reduce_only_close_until_flat():
    stub, calls = _flow_stub(short=True, pending=True)
    stub._in_short, stub._entry_price, stub._short_end_bar = True, 100.0, 99
    S.on_bar(stub, _bar(105.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    S.on_bar(stub, _bar(101.0))  # no longer breached but latched
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["short"] = False
    S.on_bar(stub, _bar(101.0))
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub.state["pending"] = False
    S.on_bar(stub, _bar(101.0))
    assert not stub._exit_pending and not stub._in_short
    stub._qty.assert_not_called()


def test_stop_boundary_uses_scaled_comparison():
    assert module.short_stop_hit(104.99, 100.0, 5.0) is False
    assert module.short_stop_hit(105.0, 100.0, 5.0) is True
    assert module.short_stop_hit(1.0, None, 5.0) is True


def test_restart_rebuilds_entry_from_average_fill():
    stub, calls = _flow_stub(short=True, avg=200.0)
    S.on_bar(stub, _bar(199.0))
    assert stub._in_short and stub._entry_price == 200.0
    assert stub._short_end_bar == stub._bar_index + PRESET["strategy"]["short_duration_bars"]
    assert calls == []
    S.on_bar(stub, _bar(210.0))
    assert calls == ["cancel", ("close", True)]


def test_restart_without_average_fill_closes():
    stub, calls = _flow_stub(short=True, avg=None)
    S.on_bar(stub, _bar(100.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub._qty.assert_not_called()


def test_duration_exit_closes_reduce_only_and_never_adds():
    stub, calls = _flow_stub(short=True)
    stub._in_short, stub._entry_price, stub._short_end_bar = True, 100.0, 1
    S.on_bar(stub, _bar(100.0))
    assert calls == [("close", True)]
    stub._qty.assert_not_called()


def test_entry_waits_for_pending_order():
    stub, _ = _flow_stub(pending=True)
    S.on_bar(stub, _bar(100.0))
    stub._qty.assert_not_called()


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
    cfg = {**PRESET["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return ImmediateShortBarBracketConfig(**cfg)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.3, "max_total_exposure_fraction": 0.24},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"risk_per_trade_pct": 150.0},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction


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
    assert profile["shorting_required"] is True
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account.get("default_leverage", 1.0)) == leverage
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
