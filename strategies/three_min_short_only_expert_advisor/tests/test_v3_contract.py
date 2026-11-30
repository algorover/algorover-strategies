"""Strategy Refactor V3 managed sizing, bracket and exit-latch tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.three_min_short_only_expert_advisor import strategy as module
from strategies.three_min_short_only_expert_advisor.strategy import ThreeMinuteShortExpert
from strategies.three_min_short_only_expert_advisor.strategy import ThreeMinuteShortExpertConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("SOLUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("SOLUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    return SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), **overrides}), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(current_equity=equity or strategy.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = ThreeMinuteShortExpert._quantity(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    c = _preset()
    quantity = _size(_sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage))
    expected = c["initial_capital"] * leverage * c["order_fraction"] / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-min-short-only-expert-advisor"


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
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"balance_total", "balance_free", "account_for_venue", "trade_size"}


def _bar_strategy(*, flat_after: int, pending=False, signal=True):
    calls, state = [], {"bars": 0}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type="BAR",
        instrument=object(), _exit_pending=False, _update=lambda bar: signal,
        portfolio=SimpleNamespace(is_flat=lambda ident: state["bars"] >= flat_after),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter_short_bracket=Mock(),
    )
    stub._latch_exit = lambda in_pos: ThreeMinuteShortExpert._latch_exit(stub, in_pos)
    stub._has_active_orders_or_position = lambda: (
        ThreeMinuteShortExpert._has_active_orders_or_position(stub))
    return stub, calls, state


def test_restart_position_without_bracket_is_latch_closed_without_entry():
    stub, calls, state = _bar_strategy(flat_after=2, pending=False)
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["bars"] = 1
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter_short_bracket.assert_not_called()
    state["bars"] = 2  # flat, nothing pending: latch clears and source signal logic resumes
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert not stub._exit_pending
    stub._enter_short_bracket.assert_called_once()


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _bar_strategy(flat_after=0, pending=True)
    stub._exit_pending = True
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert calls == ["cancel"] and stub._exit_pending
    stub._enter_short_bracket.assert_not_called()


def test_protected_position_keeps_bracket_and_does_not_add():
    stub, calls, _ = _bar_strategy(flat_after=5, pending=True)
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert calls == [] and not stub._exit_pending
    stub._enter_short_bracket.assert_not_called()


def test_flat_signal_enters_bracket():
    stub, calls, _ = _bar_strategy(flat_after=0, pending=False)
    ThreeMinuteShortExpert.on_bar(stub, SimpleNamespace(bar_type="BAR"))
    assert calls == []
    stub._enter_short_bracket.assert_called_once()


def test_bracket_children_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.enums import OrderSide, OrderType
    from nautilus_trader.model.identifiers import StrategyId, TraderId
    from nautilus_trader.model.objects import Price, Quantity
    factory = OrderFactory(trader_id=TraderId("T-001"), strategy_id=StrategyId("S-001"), clock=TestClock())
    entry, stop, take = factory.bracket(
        instrument_id=INSTRUMENT, order_side=OrderSide.SELL, quantity=Quantity.from_str("1.00"),
        entry_order_type=OrderType.MARKET, tp_price=Price.from_str("99.96"),
        sl_trigger_price=Price.from_str("100.16"), tp_post_only=False).orders
    assert not entry.is_reduce_only and stop.is_reduce_only and take.is_reduce_only


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        ThreeMinuteShortExpert(ThreeMinuteShortExpertConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.02,
            max_total_exposure_fraction=0.01))


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = ThreeMinuteShortExpertConfig.parse(json.dumps(preset))
    ThreeMinuteShortExpert(config)
    assert config.order_fraction == pytest.approx(1.0 * 75.13 / 10000.0, abs=1e-6)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert profile["shorting_required"] is True
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
