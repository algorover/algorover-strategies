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

from strategies.dual_ma_pullback_long import strategy as module
from strategies.dual_ma_pullback_long.strategy import DualMaPullbackLong as S
from strategies.dual_ma_pullback_long.strategy import DualMaPullbackLongConfig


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
    assert full == pytest.approx(expected, abs=0.01)  # instrument rounds down to 0.01
    double = _size(_sizing_stub(leverage=cfg["leverage"] * 2, max_equivalent_leverage=cfg["leverage"] * 2))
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
    assert not readers, "strategy must not read account balance to size orders"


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
    assert PRESET["strategy"]["max_equivalent_leverage"] >= leverage * PRESET["strategy"]["order_fraction"]
    backtest = PRESET["backtest"]
    for part in [backtest, *backtest.get("venue_variants", {}).values()]:
        for account in part.get("venues", {}).values():
            assert float(account["default_leverage"]) == leverage
            assert float(account["starting_balance"]) == PRESET["strategy"]["initial_capital"]
    kinds = {control["kind"] for control in MANIFEST["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        signal_bar_type="bar",
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _bar(*, open_=100.0, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type="bar", open=_price(open_), high=_price(high), low=_price(low), close=_price(close))


def _flow_stub(*, long=True, pending=False, buy_price=None, ma_long=50.0, ma_short=120.0, avg=None):
    calls = []
    state = {"long": long, "pending": pending, "avg": avg}
    ma = lambda value: SimpleNamespace(update_raw=lambda v: None, initialized=True, value=value)
    stub = SimpleNamespace(
        id="strategy",
        signal_bar_type="bar",
        instrument=object(),
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["long"],
            is_flat=lambda ident: not state["long"],
        ),
        _ma_long=ma(ma_long),
        _ma_short=ma(ma_short),
        _prev_low=None,
        _prev_bar_buy=False,
        _buy_price=buy_price,
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
        cache=SimpleNamespace(
            positions_open=lambda instrument_id, strategy_id: (
                [SimpleNamespace(avg_px_open=state["avg"])]
                if state["long"] and state["avg"] is not None else []
            ),
        ),
    )
    stub._risk_stop_breached = MethodType(S._risk_stop_breached, stub)
    stub._has_pending = lambda: state["pending"]
    stub._latch_exit = MethodType(S._latch_exit, stub)
    return stub, calls, state


def test_stop_latches_reduce_only_close_until_flat_without_entry():
    # close 30 < SMA(short) 120 and > SMA(long) 20 is a buy condition; buy price 100 → 233% drawdown.
    stub, calls, state = _flow_stub(buy_price=100.0, ma_long=20.0)
    S.on_bar(stub, _bar(close=30.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    stub._enter.assert_not_called()
    state["pending"] = True
    S.on_bar(stub, _bar(close=30.0))
    assert calls[2:] == ["cancel", ("close", True)]
    state["long"] = False
    S.on_bar(stub, _bar(close=30.0))
    assert stub._exit_pending, "latch holds while a pending order remains"
    stub._enter.assert_not_called()
    state["pending"] = False
    S.on_bar(stub, _bar(close=30.0))
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_stop_not_triggered_inside_threshold():
    stub, calls, _ = _flow_stub(buy_price=100.0, ma_long=20.0)
    S.on_bar(stub, _bar(close=34.0))  # (100 - 34) / 34 = 1.94 < 2.0
    assert calls == []
    assert not stub._exit_pending


def test_risk_stop_from_average_fill_latches_until_flat():
    # Default risk_stop_pct 10: avg fill 100 -> low 90 breaches, low 90.01 does not.
    stub, calls, state = _flow_stub(avg=100.0, ma_long=50.0, ma_short=120.0)
    S.on_bar(stub, _bar(low=90.01, close=95.0))
    assert calls == [] and not stub._exit_pending
    S.on_bar(stub, _bar(low=90.0, close=95.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    state["pending"] = True
    S.on_bar(stub, _bar(low=99.0, close=100.0))
    assert calls[2:] == ["cancel", ("close", True)]
    state["long"] = False
    S.on_bar(stub, _bar(close=100.0))
    assert stub._exit_pending, "latch holds while a pending order remains"
    state["pending"] = False
    S.on_bar(stub, _bar(close=100.0))
    assert not stub._exit_pending
    stub._enter.assert_not_called()


def test_risk_stop_runs_before_indicator_readiness():
    stub, calls, _ = _flow_stub(avg=100.0)
    stub._ma_long.initialized = False
    S.on_bar(stub, _bar(low=80.0, close=85.0))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending


def test_risk_stop_is_declared_with_positive_bounds():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions["risk_stop_pct"]["constraints"] == {"minimum": 0.1, "exclusive_maximum": 100}
    assert PRESET["strategy"]["risk_stop_pct"] == 10.0
    exits = [c for c in MANIFEST["risk_controls"] if c["kind"] == "risk_exit" and c.get("loss_exit")]
    assert any("risk_stop_pct" in c["trigger"] for c in exits)


def test_no_entry_while_long_or_pending():
    stub, calls, state = _flow_stub(long=True, ma_long=50.0, ma_short=120.0)
    S.on_bar(stub, _bar(close=100.0))
    stub._enter.assert_not_called()
    state["long"] = False
    state["pending"] = True
    S.on_bar(stub, _bar(close=100.0))
    stub._enter.assert_not_called()
    state["pending"] = False
    S.on_bar(stub, _bar(close=100.0))
    stub._enter.assert_called_once()


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMaPullbackLongConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.36},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.0001},
        {"risk_stop_pct": 0.05},
        {"risk_stop_pct": 100.0},
        {"ma_short_length": 300},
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
