"""Strategy Refactor V3 contract tests: managed sizing, exposure gate and risk exit."""

from __future__ import annotations

import ast
import json
from collections import deque
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_resistance_breakout import strategy as module
from strategies.dual_ma_resistance_breakout.strategy import DualMaResistanceBreakout as S
from strategies.dual_ma_resistance_breakout.strategy import DualMaResistanceBreakoutConfig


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


def _bar(*, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(high=_price(high), low=_price(low), close=_price(close), volume=_price(10.0))


def _flow_stub(*, long=True, pending=False, avg=100.0):
    calls = []
    state = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST"}),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["long"],
            is_flat=lambda ident: not state["long"],
        ),
        cache=SimpleNamespace(
            positions_open=lambda instrument_id: [SimpleNamespace(avg_px_open=avg)] if state["long"] else [],
        ),
        closes=[],
        highs=deque(maxlen=2),
        volumes=deque(maxlen=10),
        previous_fast_sma=None,
        previous_medium_sma=None,
        bar_index=-1,
        last_sell_bar=0,
        entry_order_id=None,
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )
    stub._has_pending_orders = lambda: state["pending"]
    stub._latch_exit = MethodType(S._latch_exit, stub)
    return stub, calls, state


def test_stop_latches_reduce_only_close_until_flat_without_entry():
    stub, calls, state = _flow_stub(avg=100.0)
    with patch.object(module, "should_enter_long", return_value=True):
        S._process_bar(stub, _bar(low=96.9), allow_entry=True)
        assert calls == ["cancel", ("close", True)]
        assert stub._exit_pending
        state["pending"] = True
        S._process_bar(stub, _bar(low=99.0), allow_entry=True)
        assert calls[2:] == ["cancel", ("close", True)]
        state["long"] = False
        S._process_bar(stub, _bar(), allow_entry=True)
        assert stub._exit_pending, "latch holds while a pending order remains"
        stub._submit_entry.assert_not_called()
        state["pending"] = False
        S._process_bar(stub, _bar(), allow_entry=True)
    assert not stub._exit_pending


def test_stop_boundary_is_strict():
    stub, calls, _ = _flow_stub(avg=100.0)
    S._process_bar(stub, _bar(low=97.0), allow_entry=True)
    assert calls == []
    assert not stub._exit_pending


def test_filled_entry_skips_take_profit_while_exit_latched():
    stub = SimpleNamespace(entry_order_id="E1", instrument=object(), _exit_pending=True,
                           submit_order=Mock())
    S.on_order_filled(stub, SimpleNamespace(client_order_id="E1"))
    stub.submit_order.assert_not_called()


def test_entry_only_when_flat_without_pending_orders():
    stub, calls, state = _flow_stub(long=True)
    stub.highs.append(100.0)
    with patch.object(module, "simple_moving_average", return_value=90.0), \
            patch.object(module, "pine_rsi", return_value=60.0), \
            patch.object(module, "should_enter_long", return_value=True):
        S._process_bar(stub, _bar(), allow_entry=True)
        stub._submit_entry.assert_not_called()
        state["long"] = False
        state["pending"] = True
        S._process_bar(stub, _bar(), allow_entry=True)
        stub._submit_entry.assert_not_called()
        state["pending"] = False
        S._process_bar(stub, _bar(close=100.0), allow_entry=True)
    stub._submit_entry.assert_called_once_with(100.0)


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMaResistanceBreakoutConfig(**payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.8, "max_total_exposure_fraction": 0.77},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_multiplier": 1.0},
        {"stop_loss_multiplier": 0.001},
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
