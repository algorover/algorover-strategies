from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.four_hour_engulfing_dynamic_exits as strategy_package
from strategies.four_hour_engulfing_dynamic_exits.strategy import Candle
from strategies.four_hour_engulfing_dynamic_exits.strategy import calculate_trade_setup


class EngulfingRulesTest(unittest.TestCase):
    def test_bullish_engulfing_uses_body_for_target_and_ticks_for_stop(self) -> None:
        setup = calculate_trade_setup(
            Candle(open=101.0, close=99.0),
            Candle(open=98.0, close=102.0),
            tp_multiplier=1.0,
            sl_ticks=100,
            tick_size=0.1,
        )
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.direction, "LONG")
        self.assertEqual(setup.target_price, 106.0)
        self.assertEqual(setup.stop_price, 92.0)

    def test_bearish_engulfing_preserves_short_direction(self) -> None:
        setup = calculate_trade_setup(
            Candle(open=99.0, close=101.0),
            Candle(open=102.0, close=98.0),
            tp_multiplier=1.5,
            sl_ticks=50,
            tick_size=0.01,
        )
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.direction, "SHORT")
        self.assertEqual(setup.target_price, 92.0)
        self.assertEqual(setup.stop_price, 98.5)

    def test_boundary_inequalities_match_pine_source(self) -> None:
        equal_boundary = calculate_trade_setup(
            Candle(open=101.0, close=99.0),
            Candle(open=99.0, close=101.0),
            tp_multiplier=1.0,
            sl_ticks=100,
            tick_size=0.01,
        )
        self.assertIsNone(equal_boundary)

        crossed_boundary = calculate_trade_setup(
            Candle(open=101.0, close=99.0),
            Candle(open=98.99, close=101.01),
            tp_multiplier=1.0,
            sl_ticks=100,
            tick_size=0.01,
        )
        self.assertIsNotNone(crossed_boundary)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.four_hour_engulfing_dynamic_exits import strategy as strategy_module
from strategies.four_hour_engulfing_dynamic_exits.strategy import FourHourEngulfingDynamicExits
from strategies.four_hour_engulfing_dynamic_exits.strategy import FourHourEngulfingDynamicExitsConfig
from strategies.four_hour_engulfing_dynamic_exits.strategy import TradeSetup

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"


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
        result = FourHourEngulfingDynamicExits._position_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "four-hour-engulfing-dynamic-exits"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


STOP_LEG = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
TP_LEG = SimpleNamespace(is_reduce_only=True, order_type=OrderType.LIMIT)


def _bar_stub(*, long=False, short=False, orders=None, previous=None):
    calls = []
    state = {"long": long, "short": short,
             "orders": [STOP_LEG, TP_LEG] if orders is None and (long or short) else (orders or []),
             "positions": [object()] if (long or short) else [], "inflight": []}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        previous=previous,
        config=SimpleNamespace(instrument_id=INSTRUMENT, tp_multiplier=1.0, sl_ticks=200),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: state["inflight"],
                              positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_reversal=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_bracket=lambda setup, price: calls.append(("bracket", setup.direction, price)),
    )
    for name in ("_latch_exit", "_has_protective_stop", "_has_pending_orders", "_is_flat"):
        setattr(stub, name, MethodType(getattr(FourHourEngulfingDynamicExits, name), stub))
    return stub, calls, state


def _bar(open_, close):
    return SimpleNamespace(open=SimpleNamespace(as_double=lambda: open_),
                           close=SimpleNamespace(as_double=lambda: close))


BULLISH = (Candle(open=101.0, close=99.0), _bar(98.0, 102.0))
BEARISH = (Candle(open=99.0, close=101.0), _bar(102.0, 98.0))


def test_flat_signal_submits_sized_bracket():
    stub, calls, _ = _bar_stub(previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=True)
    assert calls == [("bracket", "LONG", 102.0)]


def test_history_never_trades():
    stub, calls, _ = _bar_stub(previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=False)
    assert calls == []


def test_reversal_closes_first_and_does_not_open_while_opposite_open():
    stub, calls, state = _bar_stub(short=True, previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_reversal[0].direction == "LONG"
    # Close reported while the short is still open: never open the new side.
    FourHourEngulfingDynamicExits.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "bracket"]


def test_reversal_opens_after_flat_without_pending():
    stub, calls, state = _bar_stub(short=True, previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=True)
    state.update(short=False, positions=[], orders=[])
    FourHourEngulfingDynamicExits.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("bracket", "LONG", 102.0)
    assert stub._pending_reversal is None


def test_reversal_not_opened_with_pending_order():
    stub, calls, state = _bar_stub(short=True, previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=True)
    state.update(short=False, positions=[], orders=[], inflight=[object()])
    FourHourEngulfingDynamicExits.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "bracket"]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, previous=BULLISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, BULLISH[1], allow_orders=True)
    assert calls == []


def test_restart_position_without_resting_stop_is_closed_through_latch():
    # Restart: the position survives but the bracket stop leg is gone.
    stub, calls, state = _bar_stub(long=True, orders=[TP_LEG], previous=BEARISH[0])
    FourHourEngulfingDynamicExits._process_bar(stub, _bar(100.0, 100.5), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still pending: an engulfing signal must not open anything.
    state.update(long=False, positions=[], orders=[], inflight=[object()])
    FourHourEngulfingDynamicExits._process_bar(stub, BEARISH[1], allow_orders=True)
    stub.previous = BEARISH[0]
    assert not [c for c in calls if c[0] == "bracket"] and stub._exit_pending is True
    state["inflight"] = []
    FourHourEngulfingDynamicExits._process_bar(stub, BEARISH[1], allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("bracket", "SHORT", 98.0)


def test_resting_stop_leg_keeps_position_open():
    stub, calls, _ = _bar_stub(long=True, orders=[STOP_LEG], previous=Candle(open=100.0, close=100.0))
    FourHourEngulfingDynamicExits._process_bar(stub, _bar(100.0, 100.5), allow_orders=True)
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FourHourEngulfingDynamicExitsConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FourHourEngulfingDynamicExits(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FourHourEngulfingDynamicExits(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert strategy.config.sl_ticks == 200
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["sl_ticks"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert profile["shorting_required"] is True
