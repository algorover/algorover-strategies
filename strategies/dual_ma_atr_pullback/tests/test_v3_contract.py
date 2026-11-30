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

from strategies.dual_ma_atr_pullback import strategy as module
from strategies.dual_ma_atr_pullback.strategy import DualMaAtrPullbackConfig
from strategies.dual_ma_atr_pullback.strategy import DualMaAtrPullback as S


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
        result = S._position_quantity(stub, price)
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
        if isinstance(node, ast.Attribute) and node.attr in {"balance_total", "balance_free", "account_for_venue"}
    ]
    assert not readers, "strategy must not read account balance to size orders"


def _config(**overrides):
    payload = {**PRESET["strategy"], **overrides}
    payload["instrument_id"] = InstrumentId.from_str(payload["instrument_id"])
    payload["bar_type"] = BarType.from_str(payload["bar_type"])
    return DualMaAtrPullbackConfig(**payload)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"fast_ema_period": 50, "slow_ema_period": 40}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_into_managed_config():
    strategy = S(_config())
    assert strategy.config.initial_capital == PRESET["backtest"]["venues"]["BINANCE"]["starting_balance"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert not {"quantity", "order_quantity", "notional_fraction", "trade_size"} & PRESET["strategy"].keys()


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


def _bar(*, open_=100.0, high=100.2, low=99.8, close=100.0, bar_type="BAR"):
    return SimpleNamespace(
        open=_price(open_), high=_price(high), low=_price(low), close=_price(close), bar_type=bar_type,
    )


def _flow_stub(*, side=1, avg=100.0, pending=False, stop=99.0, target=102.0, ready=True):
    calls = []
    stub = SimpleNamespace(
        id="strategy",
        config=SimpleNamespace(**{**PRESET["strategy"], "instrument_id": "TEST", "bar_type": "BAR"}),
        instrument=object(),
        fast_ema=SimpleNamespace(value=101.0),
        slow_ema=SimpleNamespace(value=99.0),
        _atr_value=1.0,
        _previous_pullback=False,
        _previous_rally=False,
        _stop_price=stop,
        _target_price=target,
        _exit_pending=False,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _update_bar_state=lambda bar: None,
        _indicators_ready=lambda: ready,
        _enter=Mock(),
    )
    stub.state = {"side": side, "avg": avg, "pending": pending}
    stub.portfolio = SimpleNamespace(
        is_net_long=lambda ident: stub.state["side"] == 1,
        is_net_short=lambda ident: stub.state["side"] == -1,
    )
    stub._has_pending_orders = lambda: stub.state["pending"]
    stub._average_entry = lambda: stub.state["avg"] if stub.state["side"] else None
    for name in ("_manage_position", "_latch_risk_exit", "_has_position"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls


def test_atr_stop_latches_reduce_only_close_until_flat():
    stub, calls = _flow_stub(side=1)
    S.on_bar(stub, _bar(low=98.9))
    assert calls == ["cancel", ("close", True)]
    assert stub._exit_pending
    # Pending close order and indicators not ready: latch still closes, no entry.
    stub.state["pending"] = True
    stub._indicators_ready = lambda: False
    S.on_bar(stub, _bar())
    assert calls[2:] == ["cancel", ("close", True)]
    stub.state["side"] = 0
    S.on_bar(stub, _bar())
    assert stub._exit_pending, "latch holds while an order is pending"
    stub.state["pending"] = False
    S.on_bar(stub, _bar())
    assert not stub._exit_pending
    assert stub._stop_price == 0.0 and stub._target_price == 0.0
    stub._enter.assert_not_called()


def test_short_stop_and_band_boundaries():
    stub, calls = _flow_stub(side=-1, stop=101.0, target=98.0)
    S.on_bar(stub, _bar(high=100.9, low=98.1))
    assert calls == []
    S.on_bar(stub, _bar(high=101.0))
    assert calls == ["cancel", ("close", True)]


def test_missing_bracket_is_rebuilt_from_average_fill():
    stub, calls = _flow_stub(side=1, avg=100.0, stop=0.0, target=0.0)
    S.on_bar(stub, _bar(high=100.1, low=99.9))
    stop, target = module.protective_prices(
        entry_price=100.0, atr=1.0, stop_loss_multiplier=stub.config.stop_loss_multiplier, is_long=True,
    )
    assert (stub._stop_price, stub._target_price) == (stop, target)
    assert calls == []


def test_no_entry_while_positioned_or_pending():
    stub, calls = _flow_stub(side=0, pending=True)
    with patch.object(module, "entry_direction", return_value="LONG"):
        S.on_bar(stub, _bar())
        stub._enter.assert_not_called()
        stub.state["pending"] = False
        S.on_bar(stub, _bar())
    stub._enter.assert_called_once()


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
    )
    S.on_stop(stub)
    assert calls == ["cancel", ("close", True), "unsubscribe"]
