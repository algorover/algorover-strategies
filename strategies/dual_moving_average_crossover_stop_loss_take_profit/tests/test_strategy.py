from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_stop_loss_take_profit.strategy import (
    DualMovingAverageCrossoverStopLossTakeProfitConfig,
)
from strategies.dual_moving_average_crossover_stop_loss_take_profit.strategy import SignalDirection
from strategies.dual_moving_average_crossover_stop_loss_take_profit.strategy import crossover_direction
from strategies.dual_moving_average_crossover_stop_loss_take_profit.strategy import protective_prices


class DualMovingAverageCrossoverStopLossTakeProfitTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualMovingAverageCrossoverStopLossTakeProfitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=5,
            slow_period=200,
            stop_loss_points=50.0,
            profit_target_points=200.0,
            warmup_days=9,
            initial_capital=100000.0,
            order_fraction=0.00186,
        )

        self.assertEqual(config.fast_period, 5)
        self.assertEqual(config.slow_period, 200)
        self.assertEqual(config.stop_loss_points, 50.0)
        self.assertEqual(config.profit_target_points, 200.0)

    def test_crossover_direction_matches_pine_boundaries(self) -> None:
        self.assertIs(crossover_direction(10.0, 10.0, 11.0, 10.0), SignalDirection.LONG)
        self.assertIs(crossover_direction(10.0, 10.0, 9.0, 10.0), SignalDirection.SHORT)
        self.assertIsNone(crossover_direction(11.0, 10.0, 12.0, 10.0))
        self.assertIsNone(crossover_direction(9.0, 10.0, 8.0, 10.0))
        self.assertIsNone(crossover_direction(9.0, 10.0, 10.0, 10.0))

    def test_protective_prices_preserve_long_and_short_offsets(self) -> None:
        self.assertEqual(protective_prices(SignalDirection.LONG, 1000.0, 50.0, 200.0), (950.0, 1200.0))
        self.assertEqual(protective_prices(SignalDirection.SHORT, 1000.0, 50.0, 200.0), (1050.0, 800.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        values = dict(strategy)
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualMovingAverageCrossoverStopLossTakeProfitConfig(**values)

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)
        self.assertGreater(config.stop_loss_points, 0)
        self.assertGreater(config.profit_target_points, 0)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import PositionSide

from strategies.dual_moving_average_crossover_stop_loss_take_profit import strategy as strategy_module
from strategies.dual_moving_average_crossover_stop_loss_take_profit.strategy import (
    DualMovingAverageCrossoverStopLossTakeProfit,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
Strategy = DualMovingAverageCrossoverStopLossTakeProfit


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 5.0 * 0.00186 / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-crossover-stop-loss-take-profit"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, long=False, short=False, open_positions=None):
    calls = []
    state = {"positions": [object()] if (long or short) and open_positions is None else (open_positions or [])}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda value: value),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR,
                               stop_loss_points=50.0, profit_target_points=200.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        previous_fast_ema=1.0, previous_slow_ema=1.0, pending_reversal=None,
        _reference_price=None,
        fast_ema=SimpleNamespace(value=1.0), slow_ema=SimpleNamespace(value=1.0),
        _update_indicators=lambda close: None,
        _indicators_initialized=lambda: True,
        _restart_guard=lambda close: False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda direction, price: calls.append(("enter", direction, price)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("stop_market", kw),
            limit=lambda **kw: ("limit", kw),
        ),
    )
    for name in ("_is_flat", "_submit_protection"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close))


def _on_bar(stub, close, direction):
    with patch.object(strategy_module, "crossover_direction", return_value=direction):
        Strategy.on_bar(stub, _bar(close))


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(long=True)
    _on_bar(stub, 1800.0, SignalDirection.SHORT)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub.pending_reversal is SignalDirection.SHORT
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", SignalDirection.SHORT, 1800.0)
    assert stub.pending_reversal is None


def test_reversal_does_not_open_while_opposite_side_open():
    stub, calls, _ = _stub(long=True)
    _on_bar(stub, 1800.0, SignalDirection.SHORT)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    assert stub.pending_reversal is None


def test_flat_crossover_enters_and_aligned_crossover_does_not_pyramid():
    stub, calls, _ = _stub()
    _on_bar(stub, 1800.0, SignalDirection.LONG)
    assert calls[-1] == ("enter", SignalDirection.LONG, 1800.0)
    stub2, calls2, _ = _stub(long=True)
    _on_bar(stub2, 1800.0, SignalDirection.LONG)
    assert calls2 == []


def test_position_open_submits_reduce_only_stop_and_target_from_actual_fill():
    stub, calls, _ = _stub()
    event = SimpleNamespace(instrument_id=INSTRUMENT, side=PositionSide.LONG, quantity=1.5,
                            avg_px_open=1800.0)
    Strategy.on_position_opened(stub, event)
    (_, (kind_stop, stop)), (_, (kind_limit, target)) = calls
    assert kind_stop == "stop_market" and kind_limit == "limit"
    assert stop["order_side"] == OrderSide.SELL and stop["reduce_only"] is True
    assert stop["trigger_price"] == 1750.0 and stop["quantity"] == 1.5
    assert target["price"] == 2000.0 and target["reduce_only"] is True
    short_stub, short_calls, _ = _stub()
    short_event = SimpleNamespace(instrument_id=INSTRUMENT, side=PositionSide.SHORT, quantity=1.0,
                                  avg_px_open=1800.0)
    Strategy.on_position_opened(short_stub, short_event)
    assert short_calls[0][1][1]["trigger_price"] == 1850.0
    assert short_calls[0][1][1]["order_side"] == OrderSide.BUY


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None):
    calls = []
    position = SimpleNamespace(avg_px_open=1800.0, is_long=long, quantity=1.5)
    stub = SimpleNamespace(
        id="S-1", _exit_pending=False, pending_reversal=None,
        instrument=SimpleNamespace(make_price=lambda value: value),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_points=50.0,
                               profit_target_points=200.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=SimpleNamespace(stop_market=lambda **kw: ("stop_market", kw),
                                      limit=lambda **kw: ("limit", kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_submit_protection", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    target_left = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.LIMIT)
    stub, calls = _restart_stub(long=True, orders=[target_left])
    assert Strategy._restart_guard(stub, 1790.0) is False
    assert calls[0] == ("cancel_order", target_left)
    (_, (_, stop)), (_, (_, target)) = calls[1:]
    assert stop["trigger_price"] == 1750.0 and stop["reduce_only"] is True
    assert stop["order_side"] == OrderSide.SELL and stop["quantity"] == 1.5
    assert target["price"] == 2000.0 and target["reduce_only"] is True
    resting = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert Strategy._restart_guard(present[0], 1790.0) is False and present[1] == []


@pytest.mark.parametrize("kwargs, close", [({"positions": []}, 1790.0), ({}, 1750.0)])
def test_restart_without_record_or_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert Strategy._restart_guard(stub, close) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageCrossoverStopLossTakeProfitConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_points": 0.001},
    {"fast_period": 300},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_points"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
