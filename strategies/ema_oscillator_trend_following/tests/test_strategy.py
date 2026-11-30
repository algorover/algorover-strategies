from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_oscillator_trend_following as package
from strategies.ema_oscillator_trend_following.strategy import EmaOscillatorTrendFollowing
from strategies.ema_oscillator_trend_following.strategy import EmaOscillatorTrendFollowingConfig
from strategies.ema_oscillator_trend_following.strategy import OscillatorState
from strategies.ema_oscillator_trend_following.strategy import update_oscillator


class EmaOscillatorTrendFollowingTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = EmaOscillatorTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=200,
            factor=1.7,
            enter_oversold=True,
            max_entries=3,
            warmup_days=10,
            initial_capital=100000.0,
            order_fraction=0.3,
        )

        self.assertEqual(config.ema_length, 200)
        self.assertEqual(config.factor, 1.7)
        self.assertTrue(config.enter_oversold)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.max_entries, 3)

    def test_ema_starts_at_first_close_and_uses_source_alpha(self):
        first = update_oscillator(
            close=10.0,
            ema_length=3,
            factor=1.7,
            enter_oversold=True,
            previous=None,
        )
        second = update_oscillator(
            close=14.0,
            ema_length=3,
            factor=1.7,
            enter_oversold=True,
            previous=first.state,
        )

        self.assertEqual(first.state.ema, 10.0)
        self.assertEqual(second.state.ema, 12.0)
        self.assertEqual(second.state.value, 2.0)

    def test_population_deviation_and_oversold_crossunder(self):
        previous = OscillatorState(
            ema=10.0,
            deviations=(0.0, 2.0),
            value=-1.0,
            limit=-1.0,
        )
        update = update_oscillator(
            close=7.0,
            ema_length=3,
            factor=1.0,
            enter_oversold=True,
            previous=previous,
        )

        self.assertAlmostEqual(update.state.ema, 8.5)
        self.assertAlmostEqual(update.state.limit, -1.4337208778404378)
        self.assertTrue(update.enter_long)

    def test_overbought_mode_uses_crossover(self):
        previous = OscillatorState(
            ema=10.0,
            deviations=(-2.0, 0.0),
            value=1.0,
            limit=1.0,
        )
        update = update_oscillator(
            close=13.0,
            ema_length=3,
            factor=1.0,
            enter_oversold=False,
            previous=previous,
        )

        self.assertTrue(update.enter_long)

    def test_zero_cross_exits_in_both_directions(self):
        below = OscillatorState(ema=10.0, deviations=(-1.0,), value=-1.0, limit=None)
        above = update_oscillator(
            close=12.0,
            ema_length=3,
            factor=1.7,
            enter_oversold=True,
            previous=below,
        )
        back_below = update_oscillator(
            close=8.0,
            ema_length=3,
            factor=1.7,
            enter_oversold=True,
            previous=above.state,
        )

        self.assertTrue(above.exit_long)
        self.assertTrue(back_below.exit_long)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EmaOscillatorTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ema_length=strategy_data["ema_length"],
            factor=strategy_data["factor"],
            enter_oversold=strategy_data["enter_oversold"],
            max_entries=strategy_data["max_entries"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.ema_length, 1)
        self.assertGreater(config.factor, 0.0)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_length + 1)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [EmaOscillatorTrendFollowingConfig])
        self.assertEqual(strategies, [EmaOscillatorTrendFollowing])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy(
            "ema_oscillator_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(resolved.strategy_cls, EmaOscillatorTrendFollowing)
        self.assertIs(resolved.config_cls, EmaOscillatorTrendFollowingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_oscillator_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


class _Qty(float):
    def as_double(self) -> float:
        return float(self)


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                           make_qty=lambda raw, round_down: _Qty(int(raw * 100) / 100))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
                           instrument=_instrument())


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaOscillatorTrendFollowing._entry_quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-oscillator-trend-following"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_last_allowed_leg_fits_envelope_and_next_leg_exposure_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    envelope = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, gross=envelope - leg / 2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


def _position(qty, avg=100.0, buys=0):
    events = [SimpleNamespace(client_order_id=f"O-{i}", order_side=OrderSide.BUY)
              for i in range(buys)]
    return SimpleNamespace(quantity=_Qty(qty), avg_px_open=avg, events=events)


def _bar_stub(*, enter=False, exit_=False):
    calls = []
    state = {"positions": [], "pending": False}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=_instrument(),
        config=SimpleNamespace(**cfg),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_state=lambda bar: SimpleNamespace(enter_long=enter, exit_long=exit_),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _entry_quantity=lambda price: _Qty(1.0),
        submit_order=lambda order: calls.append(("submit", order.side, order.quantity)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side, quantity=float(quantity))),
    )
    for name in ("_position", "_leg_budget", "_open_legs", "_stop_hit", "_latch_exit",
                 "_submit_entry"):
        setattr(stub, name, MethodType(getattr(EmaOscillatorTrendFollowing, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _leg_qty(stub, legs, avg=100.0):
    budget = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    return legs * budget / (avg * 2.0) - 0.004


def test_last_allowed_leg_submits_and_next_leg_is_blocked():
    stub, calls, state = _bar_stub(enter=True)
    legs = stub.config.max_entries
    state["positions"] = [_position(_leg_qty(stub, legs - 1), buys=legs - 1)]
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("submit", OrderSide.BUY, 1.0)]
    calls.clear()
    state["positions"] = [_position(_leg_qty(stub, legs), buys=legs)]
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_restart_legs_estimated_from_cost_basis_without_order_history():
    stub, calls, state = _bar_stub(enter=True)
    state["positions"] = [_position(_leg_qty(stub, stub.config.max_entries) * 1.001, buys=1)]
    assert stub._open_legs() == stub.config.max_entries
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_no_opening_while_orders_pending():
    stub, calls, state = _bar_stub(enter=True)
    state["pending"] = True
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_zero_axis_exit_closes_actual_position_reduce_only():
    stub, calls, state = _bar_stub(enter=True, exit_=True)
    state["positions"] = [_position(3.0, buys=1)]
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_loss_cancels_and_closes_reduce_only_then_latches():
    stub, calls, state = _bar_stub(enter=True)
    state["positions"] = [_position(5.0, avg=100.0, buys=1)]
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(90.0, 85.01, 88.0))
    assert calls == [("submit", OrderSide.BUY, 1.0)]
    calls.clear()
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(90.0, 85.0, 88.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    calls.clear()
    state["positions"] = []
    state["pending"] = True
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(90.0, 85.0, 88.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(90.0, 85.0, 88.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "submit"]


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    strategy = EmaOscillatorTrendFollowing(_config())
    stub, calls, state = _bar_stub()
    stub._exit_pending = strategy._exit_pending  # fresh instance: no recorded exit state
    state["positions"] = [_position(5.0, avg=100.0)]
    EmaOscillatorTrendFollowing.on_bar(stub, _market_bar(90.0, 85.0, 88.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaOscillatorTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_entries": 4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaOscillatorTrendFollowing(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaOscillatorTrendFollowing(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.30)
    assert c.order_fraction * c.max_entries <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
