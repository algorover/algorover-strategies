"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_support_resistance_sma_crossover import strategy as module
from strategies.dynamic_support_resistance_sma_crossover.strategy import DynamicSupportResistanceSmaCrossover, DynamicSupportResistanceSmaCrossoverConfig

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
        result = DynamicSupportResistanceSmaCrossover._qty(strategy, 100.0)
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
    assert event["strategy_slug"] == "dynamic-support-resistance-sma-crossover" == _manifest()["slug"]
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
        DynamicSupportResistanceSmaCrossover(DynamicSupportResistanceSmaCrossoverConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicSupportResistanceSmaCrossover(DynamicSupportResistanceSmaCrossoverConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicSupportResistanceSmaCrossoverConfig.parse(json.dumps(preset))
    DynamicSupportResistanceSmaCrossover(config)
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


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_support_resistance_sma_crossover.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

Strategy = DynamicSupportResistanceSmaCrossover


def _reversal_strategy(state):
    from types import MethodType
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        pending_reversal=(OrderSide.BUY, "decision"),
        portfolio=SimpleNamespace(is_flat=lambda ident: state["flat"]),
        _has_active_orders=lambda: state["orders"],
        _submit_bracket=Mock(),
    )
    strategy._try_pending_reversal = MethodType(Strategy._try_pending_reversal, strategy)
    return strategy


def test_reversal_opens_only_when_flat_without_working_orders():
    state = {"flat": False, "orders": False}
    strategy = _reversal_strategy(state)
    Strategy.on_position_closed(strategy, None)
    strategy._submit_bracket.assert_not_called()
    state.update(flat=True, orders=True)  # stale bracket child still canceling
    Strategy.on_position_closed(strategy, None)
    strategy._submit_bracket.assert_not_called()
    state["orders"] = False
    Strategy.on_order_canceled(strategy, None)
    strategy._submit_bracket.assert_called_once_with(OrderSide.BUY, "decision")
    assert strategy.pending_reversal is None


def test_bracket_goes_through_managed_sizing():
    calls = SimpleNamespace(bracket=[], submitted=[])
    decision = SimpleNamespace(long_stop=90.0, long_take_profit=120.0,
                               short_stop=110.0, short_take_profit=80.0)
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"), instrument=SimpleNamespace(make_price=float),
        latest_close=100.0, _qty=Mock(return_value=None),
        order_factory=SimpleNamespace(bracket=lambda **kw: calls.bracket.append(kw) or "LIST"),
        submit_order_list=calls.submitted.append,
    )
    Strategy._submit_bracket(strategy, OrderSide.BUY, decision)
    strategy._qty.assert_called_once_with(100.0)
    assert calls.submitted == []
    strategy._qty.return_value = 2.0
    Strategy._submit_bracket(strategy, OrderSide.SELL, decision)
    assert calls.bracket[0]["quantity"] == 2.0
    assert calls.bracket[0]["sl_trigger_price"] == 110.0
    assert calls.submitted == ["LIST"]


def test_opposite_signal_cancels_and_closes_reduce_only_first():
    calls = []
    position = SimpleNamespace(is_long=True, is_short=False)
    decision = SimpleNamespace(side=OrderSide.SELL)
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="BAR"), instrument=object(), id="S",
        pending_reversal=None,
        _update_signal=lambda bar: decision,
        _restart_guard=lambda decision: False,
        cache=SimpleNamespace(positions_open=lambda **kw: [position]),
        _refresh_exit_orders=lambda is_long, decision: None,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_bracket=Mock(),
    )
    Strategy.on_bar(strategy, SimpleNamespace(bar_type="BAR"))
    assert calls == ["cancel", ("close", True)]
    assert strategy.pending_reversal == (OrderSide.SELL, decision)
    strategy._submit_bracket.assert_not_called()


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None, flat=False):
    calls = []
    position = SimpleNamespace(is_long=long, quantity=2.0)
    strategy = SimpleNamespace(
        id="S", _exit_pending=False, pending_reversal=None, latest_close=100.0,
        config=SimpleNamespace(instrument_id="TEST"),
        instrument=SimpleNamespace(make_price=lambda p: p),
        portfolio=SimpleNamespace(is_net_long=lambda i: long and not flat,
                                  is_net_short=lambda i: not long and not flat),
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
        _has_active_orders=lambda: True,
    )
    strategy._latch_exit = MethodType(DynamicSupportResistanceSmaCrossover._latch_exit, strategy)
    return strategy, calls


_LEVELS = module.SignalDecision(side=None, long_stop=95.0, long_take_profit=110.0,
                                short_stop=104.0, short_take_profit=92.0)


def test_restart_missing_stop_is_resubmitted_reduce_only_at_source_levels():
    target_left = SimpleNamespace(is_reduce_only=True, order_type=OrderType.LIMIT)
    strategy, calls = _restart_stub(long=False, orders=[target_left])
    assert DynamicSupportResistanceSmaCrossover._restart_guard(strategy, _LEVELS) is False
    assert calls[0] == ("cancel_order", target_left)
    (kind, stop), (_, target) = calls[1:]
    assert kind == "stop" and stop["trigger_price"] == 104.0 and stop["reduce_only"] is True
    assert stop["order_side"] == OrderSide.BUY and stop["quantity"] == 2.0
    assert target["price"] == 92.0 and target["reduce_only"] is True
    resting = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert DynamicSupportResistanceSmaCrossover._restart_guard(present[0], _LEVELS) is False
        assert present[1] == []
    flat, flat_calls = _restart_stub(orders=[target_left], flat=True)
    assert DynamicSupportResistanceSmaCrossover._restart_guard(flat, _LEVELS) is False
    assert flat_calls == [("cancel_order", target_left)]


@pytest.mark.parametrize("kwargs, levels", [
    ({"positions": []}, _LEVELS), ({}, None),
])
def test_restart_without_record_or_levels_latches_close(kwargs, levels):
    strategy, calls = _restart_stub(**kwargs)
    assert DynamicSupportResistanceSmaCrossover._restart_guard(strategy, levels) is True
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
