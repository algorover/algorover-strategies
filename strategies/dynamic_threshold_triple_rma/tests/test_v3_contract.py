"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_threshold_triple_rma import strategy as module
from strategies.dynamic_threshold_triple_rma.strategy import DynamicThresholdTripleRma, DynamicThresholdTripleRmaConfig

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
        result = DynamicThresholdTripleRma._quantity(strategy, 100.0)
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
    assert event["strategy_slug"] == "dynamic-threshold-triple-rma" == _manifest()["slug"]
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
        DynamicThresholdTripleRma(DynamicThresholdTripleRmaConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicThresholdTripleRma(DynamicThresholdTripleRmaConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicThresholdTripleRmaConfig.parse(json.dumps(preset))
    DynamicThresholdTripleRma(config)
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


from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402

from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_threshold_triple_rma.strategy import SignalSnapshot  # noqa: E402

Strategy = DynamicThresholdTripleRma


def _bar_strategy(state, signal):
    calls = []
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="BAR", stop_loss_ticks=10.0),
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        id="S", _exit_pending=False, _pending_entry=None,
        _bracket_side=None, _stop_price=0.0, _take_profit_price=0.0,
        _advance=Mock(return_value=signal),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["side"] == "long",
            is_net_short=lambda ident: state["side"] == "short",
            is_flat=lambda ident: state["side"] is None),
        _has_pending=lambda: state.get("pending", False),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    for name in ("_exit_hit", "_clear_bracket", "_arm_bracket", "_drive_exit", "_reverse",
                 "_try_pending_entry"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    return strategy, calls


def _bar(low, high=None, close=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type="BAR", low=value(low), high=value(high or low),
                           close=value(close or low))


def test_tick_stop_latches_reduce_only_close_until_flat_without_pending():
    state = {"side": "long"}
    strategy, calls = _bar_strategy(state, SignalSnapshot(long=True, short=False, trending=True,
                                                          slow_rma=90.0))
    strategy._arm_bracket(OrderSide.BUY, 100.0, 120.0)  # stop 99.90, target 120
    Strategy.on_bar(strategy, _bar(99.9, high=100.0))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending
    strategy._advance.assert_not_called()  # source: the exit bar does not advance indicators
    Strategy.on_bar(strategy, _bar(100.5))
    assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
    state.update(side=None, pending=True)
    Strategy.on_bar(strategy, _bar(100.5))
    assert strategy._exit_pending
    state["pending"] = False
    Strategy.on_bar(strategy, _bar(100.5))
    assert not strategy._exit_pending
    strategy._enter.assert_not_called()


def test_position_without_armed_levels_fails_closed():
    state = {"side": "short"}
    strategy, calls = _bar_strategy(state, None)
    Strategy.on_bar(strategy, _bar(100.0))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    state = {"side": "short"}
    strategy, calls = _bar_strategy(state, SignalSnapshot(long=True, short=False, trending=True,
                                                          slow_rma=95.0))
    strategy._arm_bracket(OrderSide.SELL, 100.0, 80.0)  # stop 100.10, target 80
    Strategy.on_bar(strategy, _bar(99.0, high=100.05, close=100.0))
    assert calls == [("close", True)]
    strategy._enter.assert_not_called()
    assert strategy._bracket_side is None
    Strategy.on_position_closed(strategy, None)
    strategy._enter.assert_not_called()  # still short
    state["side"] = None
    Strategy.on_position_closed(strategy, None)
    strategy._enter.assert_called_once_with(OrderSide.BUY, 100.0)
    assert strategy._bracket_side == OrderSide.BUY
    assert strategy._stop_price == pytest.approx(99.9)


def test_flat_signal_arms_and_enters():
    state = {"side": None}
    strategy, _ = _bar_strategy(state, SignalSnapshot(long=False, short=True, trending=False,
                                                      slow_rma=105.0))
    Strategy.on_bar(strategy, _bar(99.0, high=101.0, close=100.0))
    strategy._enter.assert_called_once_with(OrderSide.SELL, 100.0)
    assert strategy._stop_price == pytest.approx(100.1)


def test_invalid_stop_ticks_rejected():
    with pytest.raises(ValueError, match="stop_loss_ticks"):
        Strategy(DynamicThresholdTripleRmaConfig.parse(
            json.dumps({**_preset(), "stop_loss_ticks": 0.5})))
