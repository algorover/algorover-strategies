"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_support_resistance_breakout import strategy as module
from strategies.dynamic_support_resistance_breakout.strategy import DynamicSupportResistanceBreakout, DynamicSupportResistanceBreakoutConfig


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_support_resistance_breakout.strategy as strategy_module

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
        result = DynamicSupportResistanceBreakout._qty(strategy, 100.0)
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
    assert event["strategy_slug"] == "dynamic-support-resistance-breakout" == _manifest()["slug"]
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
        DynamicSupportResistanceBreakout(DynamicSupportResistanceBreakoutConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicSupportResistanceBreakout(DynamicSupportResistanceBreakoutConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicSupportResistanceBreakoutConfig.parse(json.dumps(preset))
    DynamicSupportResistanceBreakout(config)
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


def test_fixed_risk_multiplier_reproduces_source_and_is_bounded():
    # Source: 10000 * 0.01 / 20 = 5 units at 1000 -> notional 5000 = 0.5 x capital.
    assert module.risk_size_multiplier(entry_price=1000.0, risk_per_unit=20.0, risk_percent=0.01,
                                       order_fraction=1.0, max_size_multiplier=1.0) == pytest.approx(0.5)
    # A tight stop would exceed capital; the multiplier is capped.
    assert module.risk_size_multiplier(entry_price=1000.0, risk_per_unit=1.0, risk_percent=0.01,
                                       order_fraction=1.0, max_size_multiplier=1.0) == 1.0
    assert module.risk_size_multiplier(entry_price=1000.0, risk_per_unit=0.0, risk_percent=0.01,
                                       order_fraction=1.0, max_size_multiplier=1.0) == 0.0


def _bracket_strategy(quantity):
    from nautilus_trader.model.enums import OrderSide
    calls = SimpleNamespace(qty=[], bracket=[], submitted=[])
    strategy = SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), "instrument_id": "ETHUSDT-PERP.BINANCE"}),
        instrument=SimpleNamespace(make_price=lambda value: value),
        log=SimpleNamespace(warning=lambda message: None),
        order_factory=SimpleNamespace(bracket=lambda **kw: calls.bracket.append(kw) or "LIST"),
        submit_order_list=lambda order_list: calls.submitted.append(order_list),
    )
    strategy._qty = lambda price, multiplier: calls.qty.append((price, multiplier)) or quantity
    return strategy, calls, OrderSide


def test_bracket_entry_goes_through_managed_sizing():
    strategy, calls, side = _bracket_strategy(quantity=5.0)
    DynamicSupportResistanceBreakout._submit_bracket(strategy, side.BUY, 1000.0, 980.0)
    assert calls.qty == [(1000.0, pytest.approx(0.5 / strategy.config.order_fraction))]
    assert calls.bracket[0]["quantity"] == 5.0
    assert calls.bracket[0]["sl_trigger_price"] == 980.0
    assert calls.bracket[0]["tp_price"] == pytest.approx(1040.0)
    assert calls.submitted == ["LIST"]


def test_rejected_sizing_submits_nothing():
    strategy, calls, side = _bracket_strategy(quantity=None)
    DynamicSupportResistanceBreakout._submit_bracket(strategy, side.SELL, 1000.0, 1020.0)
    assert calls.qty and calls.bracket == [] and calls.submitted == []


def test_bracket_children_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.identifiers import InstrumentId, StrategyId, TraderId
    from nautilus_trader.model.objects import Price, Quantity
    factory = OrderFactory(TraderId("T-1"), StrategyId("S-1"), TestClock())
    orders = factory.bracket(instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                             order_side=OrderSide.BUY, quantity=Quantity.from_str("1"),
                             tp_price=Price.from_str("110"), tp_post_only=False,
                             sl_trigger_price=Price.from_str("90")).orders
    assert [order.is_reduce_only for order in orders] == [False, True, True]


def _restart_strategy(*, orders=(), record=True):
    from types import MethodType
    calls = []
    state = {"flat": False, "pending": False}
    position = SimpleNamespace(is_long=True, avg_px_open=100.0)
    strategy = SimpleNamespace(
        id="S-1", instrument=object(), _exit_pending=False,
        config=SimpleNamespace(**{**_preset(), "instrument_id": "ETHUSDT-PERP.BINANCE", "bar_type": "bar"}),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"]),
        cache=SimpleNamespace(
            positions_open=lambda **kw: [] if state["flat"] or not record else [position],
            orders_open=lambda **kw: list(orders) if not state["flat"] else ([object()] if state["pending"] else []),
            orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _update_signal=lambda bar, is_flat: module.BreakoutSignal(False, False, None),
    )
    for name in ("_stop_protected", "_latch_exit"):
        setattr(strategy, name, MethodType(getattr(DynamicSupportResistanceBreakout, name), strategy))
    return strategy, calls, state


def _working(kind, side="SELL"):
    from nautilus_trader.model.enums import OrderSide, OrderType
    return SimpleNamespace(order_type=getattr(OrderType, kind), side=getattr(OrderSide, side),
                           is_reduce_only=True)


def test_restart_resting_stop_present_keeps_position():
    strategy, calls, _ = _restart_strategy(orders=[_working("STOP_MARKET"), _working("LIMIT")])
    DynamicSupportResistanceBreakout.on_bar(strategy, SimpleNamespace(bar_type="bar"))
    assert calls == [] and strategy._exit_pending is False


@pytest.mark.parametrize("case", ["stop_missing", "no_record"])
def test_restart_missing_resting_stop_latch_closes_until_flat(case):
    orders = [_working("LIMIT")] if case == "stop_missing" else [_working("STOP_MARKET")]
    strategy, calls, state = _restart_strategy(orders=orders, record=case != "no_record")
    bar = SimpleNamespace(bar_type="bar")
    DynamicSupportResistanceBreakout.on_bar(strategy, bar)
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending is True
    state["flat"], state["pending"] = True, True
    DynamicSupportResistanceBreakout.on_bar(strategy, bar)
    assert strategy._exit_pending is True
    state["pending"] = False
    DynamicSupportResistanceBreakout.on_bar(strategy, bar)
    assert strategy._exit_pending is False


def test_invalid_risk_percent_rejected():
    with pytest.raises(ValueError, match="risk_percent"):
        DynamicSupportResistanceBreakout(DynamicSupportResistanceBreakoutConfig.parse(
            json.dumps({**_preset(), "risk_percent": 1.5})))
