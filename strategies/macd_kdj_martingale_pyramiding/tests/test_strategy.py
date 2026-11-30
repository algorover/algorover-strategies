from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_kdj_martingale_pyramiding import __all__
from strategies.macd_kdj_martingale_pyramiding.strategy import MacdKdjMartingalePyramiding
from strategies.macd_kdj_martingale_pyramiding.strategy import MacdKdjMartingalePyramidingConfig
from strategies.macd_kdj_martingale_pyramiding.strategy import bar_price_path
from strategies.macd_kdj_martingale_pyramiding.strategy import combined_signal
from strategies.macd_kdj_martingale_pyramiding.strategy import next_addition_state
from strategies.macd_kdj_martingale_pyramiding.strategy import protective_exit_state


class SignalTest(unittest.TestCase):
    def test_requires_macd_and_kdj_cross_on_same_bar(self) -> None:
        self.assertEqual(
            combined_signal(-1.0, 0.0, 1.0, 0.0, 20.0, 30.0, 40.0, 30.0, True, True),
            "LONG",
        )
        self.assertIsNone(
            combined_signal(-1.0, 0.0, 1.0, 0.0, 40.0, 30.0, 50.0, 30.0, True, True),
        )

    def test_preserves_short_direction_and_enable_switches(self) -> None:
        values = (1.0, 0.0, -1.0, 0.0, 40.0, 30.0, 20.0, 30.0)
        self.assertEqual(combined_signal(*values, True, True), "SHORT")
        self.assertIsNone(combined_signal(*values, True, False))


class AdditionTest(unittest.TestCase):
    def test_long_waits_for_adverse_move_then_rebound(self) -> None:
        pending, extreme, add_now = next_addition_state(1, 98.9, 99.0, 0.005, False, None)
        self.assertEqual((pending, extreme, add_now), (True, 98.9, False))
        self.assertEqual(
            next_addition_state(1, 99.5, 99.0, 0.005, pending, extreme),
            (False, 98.9, True),
        )

    def test_short_tracks_the_high_before_rebound(self) -> None:
        pending, extreme, _ = next_addition_state(-1, 101.1, 101.0, 0.005, False, None)
        pending, extreme, add_now = next_addition_state(-1, 102.0, 101.0, 0.005, pending, extreme)
        self.assertEqual((pending, extreme, add_now), (True, 102.0, False))
        self.assertEqual(
            next_addition_state(-1, 101.4, 101.0, 0.005, pending, extreme),
            (False, 102.0, True),
        )


class ExitTest(unittest.TestCase):
    def test_fixed_stop_uses_position_average(self) -> None:
        result = protective_exit_state(1, (100.0, 94.0, 95.0, 95.0), 100.0, 0.06, 0.02, 0.003, False, None)
        self.assertTrue(result[0])

    def test_long_trailing_exit_activates_then_retraces(self) -> None:
        result = protective_exit_state(1, (100.0, 102.5, 102.0, 102.1), 100.0, 0.06, 0.02, 0.003, False, None)
        self.assertTrue(result[0])
        self.assertTrue(result[1])

    def test_short_trailing_exit_preserves_direction(self) -> None:
        result = protective_exit_state(-1, (100.0, 97.5, 98.0, 97.9), 100.0, 0.06, 0.02, 0.003, False, None)
        self.assertTrue(result[0])

    def test_bar_path_matches_broker_emulator_order(self) -> None:
        self.assertEqual(bar_price_path(99.0, 100.0, 90.0, 95.0), (99.0, 100.0, 90.0, 95.0))
        self.assertEqual(bar_price_path(91.0, 100.0, 90.0, 95.0), (91.0, 90.0, 100.0, 95.0))


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MacdKdjMartingalePyramidingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            order_fraction=0.05,
            macd_fast_length=9,
            macd_slow_length=26,
            macd_signal_smoothing=9,
            kdj_length=14,
            kdj_smooth_k=3,
            kdj_smooth_d=3,
            enable_long=True,
            enable_short=True,
            max_additions=5,
            add_position_percent=1.0,
            rebound_percent=0.5,
            add_multiplier=1.0,
            take_profit_trigger=2.0,
            trailing_stop_percent=0.3,
            stop_loss_percent=6.0,
            warmup_days=2,
        )
        self.assertEqual(config.order_fraction, 0.05)
        self.assertEqual(config.max_additions, 5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MacdKdjMartingalePyramidingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertLessEqual(config.max_additions, 10)

    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["MacdKdjMartingalePyramiding", "MacdKdjMartingalePyramidingConfig"],
        )
        self.assertTrue(issubclass(MacdKdjMartingalePyramidingConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdKdjMartingalePyramiding, Strategy))



# ============================================================ V3 managed runtime

import ast
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.macd_kdj_martingale_pyramiding import strategy as strategy_module
from strategies.macd_kdj_martingale_pyramiding.strategy import leg_budget_multiple

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "macd-kdj-martingale-pyramiding"
INSTRUMENT = "TEST"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return MacdKdjMartingalePyramidingConfig(**values)


def _sizing_stub(**overrides):
    cfg = dict(_preset()["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0, multiplier=None):
    snapshot = SimpleNamespace(current_equity=equity or stub.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if multiplier is None:
            result = MacdKdjMartingalePyramiding._qty(stub, price)
        else:
            result = MacdKdjMartingalePyramiding._qty(stub, price, strategy_size_multiplier=multiplier)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 5.0, 10.0])
def test_v3_sizing_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _sizing_stub(leverage=leverage, max_equivalent_leverage=leverage)
    quantity = _size(stub)
    cfg = stub.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved" and event["strategy_slug"] == SLUG


def test_v3_preset_base_leg_matches_legacy_notional():
    cfg = _preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(50000.0)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(stub, gross=cap)
    elif kind == "reservation":
        result = _size(stub, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_snapshot_and_no_balance_reads():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


# ------------------------------------------------------------------ leg budget


def test_v3_static_martingale_budget_invariant():
    preset = _preset()["strategy"]
    legs = leg_budget_multiple(preset["max_additions"], preset["add_multiplier"])
    assert legs == pytest.approx(6.0)
    assert preset["order_fraction"] * legs <= preset["max_total_exposure_fraction"] <= 1
    MacdKdjMartingalePyramiding(_config())
    with pytest.raises(ValueError):
        MacdKdjMartingalePyramiding(_config(max_additions=7))  # 8 legs x 0.05 > 0.36
    with pytest.raises(ValueError):
        MacdKdjMartingalePyramiding(_config(add_multiplier=1.2))  # 9.93 x 0.05 > 0.36
    MacdKdjMartingalePyramiding(_config(add_multiplier=1.2, max_total_exposure_fraction=0.5))


def test_v3_last_allowed_leg_succeeds_and_next_is_rejected(capsys):
    stub = _sizing_stub()
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction  # Explicit ladder test cap.
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    # Sixth leg (fifth addition) fits on top of five filled legs.
    assert _size(stub, gross=5 * leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Anything beyond the envelope is rejected by the shared cap ...
    assert _size(stub, gross=cfg.initial_capital * cfg.leverage
                 * cfg.max_total_exposure_fraction - leg / 2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # ... and a reserved (unfilled) leg counts the same as a filled one.
    assert _size(stub, gross=5 * leg, reserved=leg * 1.5) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_max_martingale_multiplier_stays_inside_cap(capsys):
    stub = _sizing_stub(add_multiplier=1.2, max_total_exposure_fraction=0.5)
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    prior = leg * sum(1.2 ** i for i in range(5))
    quantity = _size(stub, gross=prior, multiplier=1.2 ** 5)
    assert float(quantity) == pytest.approx(leg * 1.2 ** 5 / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["context"]["strategy_size_multiplier"] == pytest.approx(1.2 ** 5)


# ------------------------------------------------------------------ order path


def _bar_ns(*, open_=100.0, high=100.5, low=99.5, close=100.0):
    return SimpleNamespace(bar_type="signal", open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _harness(*, side=0, avg=100.0, pending=False, positions=None, signal=None, position_side=None,
             additions=0):
    calls = []
    real = _config()
    cfg = SimpleNamespace(**{f: getattr(real, f) for f in real.__struct_fields__})
    cfg.instrument_id = INSTRUMENT
    cfg.bar_type = "signal"
    state = SimpleNamespace(
        long=side > 0, short=side < 0, pending=pending, signal=signal,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=side > 0, avg_px_open=avg)] if side else []),
    )
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(multiplier=1.0), config=cfg,
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, position_side=side if position_side is None else position_side,
        additions=additions, next_add_price=99.0 if side >= 0 else 101.0, add_pending=False,
        adverse_extreme=None, trailing_active=False, trailing_extreme=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.order_side)),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw)),
    )
    for name, value in vars(MacdKdjMartingalePyramiding).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._update_indicator = lambda bar: None
    stub._signal = lambda: state.signal
    stub._qty = Mock(return_value=3.0)
    return stub, calls, state


def test_v3_initial_entry_uses_base_sizing():
    stub, calls, _ = _harness(signal="LONG")
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("submit", OrderSide.BUY)]
    stub._qty.assert_called_once_with(100.0)


def test_v3_addition_uses_martingale_multiplier_and_stops_at_max():
    stub, calls, _ = _harness(side=1, avg=100.0, additions=2)
    stub.config.add_multiplier = 1.5
    stub.add_pending, stub.adverse_extreme = True, 98.0
    stub.on_bar(_bar_ns(open_=98.5, high=98.6, low=98.4, close=98.5))  # rebound > 0.5%
    assert calls == [("submit", OrderSide.BUY)]
    assert stub._qty.call_args.kwargs["strategy_size_multiplier"] == pytest.approx(1.5 ** 3)
    assert stub.additions == 3
    stub2, calls2, _ = _harness(side=1, avg=100.0, additions=5)
    stub2.add_pending, stub2.adverse_extreme = True, 98.0
    stub2.on_bar(_bar_ns(open_=98.5, high=98.6, low=98.4, close=98.5))
    assert calls2 == []
    stub2._qty.assert_not_called()


def test_v3_no_addition_while_order_pending():
    stub, calls, _ = _harness(side=1, pending=True)
    stub.add_pending, stub.adverse_extreme = True, 98.0
    stub.on_bar(_bar_ns(open_=98.5, high=98.6, low=98.4, close=98.5))
    assert calls == []
    stub._qty.assert_not_called()


def test_v3_restart_position_without_leg_state_gets_no_addition_but_keeps_stop():
    stub, calls, _ = _harness(side=-1, avg=100.0, position_side=0)
    stub.next_add_price = 0.0  # fresh state after restart
    for close in (101.0, 100.4):
        stub.on_bar(_bar_ns(open_=close, high=close + 0.1, low=close - 0.1, close=close))
    stub._qty.assert_not_called()
    assert calls == []
    stub.on_bar(_bar_ns(open_=105.0, high=106.0, low=104.0, close=105.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_stop_from_average_fill_latches_until_flat():
    stub, calls, state = _harness(side=1, avg=100.0)
    stub.on_bar(_bar_ns(open_=99.0, high=99.1, low=93.9, close=95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    calls.clear()
    state.signal = "SHORT"
    stub.on_bar(_bar_ns())  # still open: keep closing, no entry
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _harness(side=1, positions=[], signal="LONG")
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub._qty.assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(side=1)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.on_stop()
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.05, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
    {"trailing_stop_percent": 0.001},
    {"max_additions": 11},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MacdKdjMartingalePyramiding(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    MacdKdjMartingalePyramiding(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "initial_order_notional" not in strategy
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    assert definitions["trailing_stop_percent"]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
