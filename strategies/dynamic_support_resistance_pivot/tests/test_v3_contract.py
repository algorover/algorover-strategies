"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_support_resistance_pivot import strategy as module
from strategies.dynamic_support_resistance_pivot.strategy import DynamicSupportResistancePivot, DynamicSupportResistancePivotConfig

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicSupportResistancePivot._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    c = strategy.config
    quantity = _size(strategy)
    expected = c.initial_capital * leverage * c.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-support-resistance-pivot" == _manifest()["slug"]
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "balance_free", "account_for_venue"}]
    assert reads == []


def test_invalid_envelope_config_rejected():
    preset = _preset()
    with pytest.raises(ValueError):
        DynamicSupportResistancePivot(DynamicSupportResistancePivotConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicSupportResistancePivot(DynamicSupportResistancePivotConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicSupportResistancePivotConfig.parse(json.dumps(preset))
    DynamicSupportResistancePivot(config)
    manifest = _manifest()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    document = json.loads((PACKAGE / "configs/default.json").read_text())
    for venue in document["backtest"]["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue["default_leverage"] == preset["leverage"]
    assert 0 < preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


from unittest.mock import Mock  # noqa: E402

from nautilus_trader.model.enums import OrderSide, OrderType  # noqa: E402


def _flip_strategy(state):
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"), instrument=object(), id="S",
        _pending_flip_side=OrderSide.SELL,
        portfolio=SimpleNamespace(is_flat=lambda ident: state["flat"]),
        cache=SimpleNamespace(orders_open=lambda **kw: state["open"],
                              orders_inflight=lambda **kw: []),
        _submit_entry=Mock(),
    )
    return strategy


def test_flip_opens_only_when_flat_without_working_orders():
    state = {"flat": False, "open": []}
    strategy = _flip_strategy(state)
    DynamicSupportResistancePivot._try_pending_flip(strategy)
    strategy._submit_entry.assert_not_called()  # opposite side still open
    state.update(flat=True, open=["take-profit being canceled"])
    DynamicSupportResistancePivot._try_pending_flip(strategy)
    strategy._submit_entry.assert_not_called()
    state["open"] = []
    DynamicSupportResistancePivot._try_pending_flip(strategy)
    strategy._submit_entry.assert_called_once_with(OrderSide.SELL)
    assert strategy._pending_flip_side is None


def test_signal_while_positioned_closes_reduce_only_first():
    calls = []
    snapshot = SimpleNamespace(short_signal=True, long_signal=False)
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"), _last_close=None, _pending_flip_side=None,
        _signals=SimpleNamespace(update=lambda **kw: snapshot),
        _has_entry_pending=lambda: False,
        _restart_guard=lambda close: False,
        portfolio=SimpleNamespace(is_net_long=lambda ident: True, is_net_short=lambda ident: False),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    bar = SimpleNamespace(high=value(11.0), low=value(9.0), close=value(10.0))
    DynamicSupportResistancePivot._update_signals(strategy, bar, trade=True)
    assert calls == ["cancel", ("close", True)]
    assert strategy._pending_flip_side == OrderSide.SELL
    strategy._submit_entry.assert_not_called()


def test_entry_uses_managed_sizing_and_skips_rejection():
    submitted = []
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"), instrument=object(), _last_close=61.0,
        _qty=Mock(return_value=None),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=submitted.append,
    )
    DynamicSupportResistancePivot._submit_entry(strategy, OrderSide.BUY)
    strategy._qty.assert_called_once_with(61.0)
    assert submitted == []
    strategy._qty.return_value = 1.0
    DynamicSupportResistancePivot._submit_entry(strategy, OrderSide.BUY)
    assert submitted[0]["quantity"] == 1.0


def test_invalid_stop_loss_rejected():
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DynamicSupportResistancePivot(DynamicSupportResistancePivotConfig.parse(
            json.dumps({**_preset(), "stop_loss_pct": 0.05})))


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None):
    calls = []
    position = SimpleNamespace(avg_px_open=100.0, is_long=long, quantity=2.0)
    strategy = SimpleNamespace(
        id="S", _exit_pending=False, _pending_flip_side=None,
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=10.0, take_profit_pct=26.0),
        instrument=SimpleNamespace(make_price=lambda p: p),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=SimpleNamespace(stop_market=lambda **kw: ("stop", kw),
                                      limit=lambda **kw: ("limit", kw)),
        submit_order=calls.append,
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
    )
    for name in ("_submit_protection", "_latch_exit"):
        setattr(strategy, name, MethodType(getattr(DynamicSupportResistancePivot, name), strategy))
    return strategy, calls


def test_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    strategy, calls = _restart_stub(long=True)
    assert DynamicSupportResistancePivot._restart_guard(strategy, 95.0) is False
    (kind, stop), (_, target) = calls
    assert kind == "stop" and stop["trigger_price"] == pytest.approx(90.0)
    assert stop["reduce_only"] is True and stop["order_side"] == OrderSide.SELL
    assert stop["quantity"] == 2.0
    assert target["price"] == pytest.approx(126.0) and target["reduce_only"] is True
    resting = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert DynamicSupportResistancePivot._restart_guard(present[0], 95.0) is False
        assert present[1] == []


@pytest.mark.parametrize("kwargs, close", [({"positions": []}, 95.0), ({"long": False}, 111.0)])
def test_restart_without_record_or_crossed_stop_latches_close(kwargs, close):
    strategy, calls = _restart_stub(**kwargs)
    assert DynamicSupportResistancePivot._restart_guard(strategy, close) is True
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
