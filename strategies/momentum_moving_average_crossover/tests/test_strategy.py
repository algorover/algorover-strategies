from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_moving_average_crossover.strategy import MomentumMovingAverageCrossoverConfig
from strategies.momentum_moving_average_crossover.strategy import SourceSignals
from strategies.momentum_moving_average_crossover.strategy import SourceState
from strategies.momentum_moving_average_crossover.strategy import advance_source_state
from strategies.momentum_moving_average_crossover.strategy import calculate_source_signals


class MomentumMovingAverageCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = MomentumMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=3,
            slow_period=15,
            fast_exit_period=3,
            exit_tuner=0.005,
            reentry_size_multiplier=0.25,
            warmup_days=15,
        )

        self.assertEqual(config.fast_period, 3)
        self.assertEqual(config.slow_period, 15)
        self.assertEqual(config.fast_exit_period, 3)
        self.assertEqual(config.exit_tuner, 0.005)
        self.assertEqual(config.reentry_size_multiplier, 0.25)

    def test_entry_crosses_use_high_and_low_ema_sources(self) -> None:
        signals = calculate_source_signals(
            high=12.0,
            low=8.0,
            fast_ema=11.0,
            fast_exit_ema=10.0,
            slow_high_ema=10.0,
            slow_low_ema=9.0,
            previous_fast_ema=9.0,
            previous_fast_exit_ema=9.0,
            previous_slow_high_ema=10.0,
            previous_slow_low_ema=8.0,
            previous_bull_exit=False,
            bull_exit_two_bars_ago=False,
            previous_bear_exit=False,
            exit_tuner=0.005,
        )

        self.assertTrue(signals.enter_long)
        self.assertFalse(signals.enter_short)

    def test_bear_reentry_preserves_mixed_exit_history(self) -> None:
        signals = calculate_source_signals(
            high=10.0,
            low=7.0,
            fast_ema=8.0,
            fast_exit_ema=9.0,
            slow_high_ema=11.0,
            slow_low_ema=9.0,
            previous_fast_ema=8.5,
            previous_fast_exit_ema=9.0,
            previous_slow_high_ema=11.0,
            previous_slow_low_ema=9.0,
            previous_bull_exit=True,
            bull_exit_two_bars_ago=True,
            previous_bear_exit=False,
            exit_tuner=0.005,
        )

        self.assertTrue(signals.bear_reenter)

    def test_state_order_preserves_source_exit_gates_and_short_reentry_assignment(self) -> None:
        exiting_state, exiting_actions = advance_source_state(
            SourceState(long_open=True, short_open=True),
            SourceSignals(False, False, True, True, False, False),
        )
        self.assertEqual(exiting_state, SourceState())
        self.assertFalse(exiting_actions.exit_long)
        self.assertFalse(exiting_actions.exit_short)

        reentry_state, reentry_actions = advance_source_state(
            SourceState(),
            SourceSignals(False, False, False, False, False, True),
        )
        self.assertEqual(reentry_state, SourceState(long_open=True, short_open=False))
        self.assertTrue(reentry_actions.reenter_short)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = MomentumMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            fast_exit_period=strategy["fast_exit_period"],
            exit_tuner=strategy["exit_tuner"],
            reentry_size_multiplier=strategy["reentry_size_multiplier"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_period)
        self.assertGreater(config.reentry_size_multiplier, 0.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_moving_average_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumMovingAverageCrossover
CfgCls = strategy_module.MomentumMovingAverageCrossoverConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(20000.0 * 1.0 * 0.372035 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(20000.0 * 2.0 * 0.372035 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-moving-average-crossover"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 100.0},
    {"reentry_size_multiplier": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy 4 ETH at the 2026-05-22..2026-08-20 median daily close 1860.175.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(7440.7)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_reentry_multiplier_scales_target_notional(capsys):
    stub = _sizing_stub()
    full = _size(stub)
    _event(capsys)
    quarter = _size(stub, 0.25)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert quarter == pytest.approx(full * 0.25, abs=0.01)


def _actions(**kw):
    base = dict(enter_long=False, reenter_long=False, exit_long=False,
                enter_short=False, reenter_short=False, exit_short=False)
    base.update(kw)
    return strategy_module.SourceActions(**base)


def _bar_stub(*, side=0, pending=False, avg_px_open=100.0, positions=None, actions=None):
    calls = []
    state = {"side": side, "pending": pending, "actions": actions or _actions(),
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        source_state=strategy_module.SourceState(),
        _update_and_calculate=lambda bar: calls.append(("signal",)) or object(),
        _remember_exit_signals=lambda signals: None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] == 1,
                                  is_net_short=lambda i: state["side"] == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda s, m, price: calls.append(("enter", s, m, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_submit_entry", "_close_position",
                 "_position_side"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, state, bar):
    with patch.object(strategy_module, "advance_source_state",
                      return_value=(stub.source_state, state["actions"])):
        Cls.on_bar(stub, bar)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_entry_and_reentry_use_sizing_multiplier():
    stub, calls, state = _bar_stub(actions=_actions(reenter_short=True))
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 0.25, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, actions=_actions(enter_short=True))
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 1.0, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 1.0, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 1.0, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 1.0, 100.0)


def test_same_bar_exit_after_reversal_cancels_deferred_entry():
    stub, calls, state = _bar_stub(side=1, actions=_actions(enter_short=True, exit_short=True))
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert stub._deferred_entry is None
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0)
    _run(stub, state, _bar(100.0, 90.01, 95.0))
    assert _orders(calls) == []
    state["actions"] = _actions(enter_short=True)
    _run(stub, state, _bar(100.0, 90.0, 95.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state.update(side=0, positions=[], pending=True, actions=_actions(enter_long=True))
    _run(stub, state, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, state, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 1.0, 95.5)


def test_short_stop_uses_scaled_boundary():
    stub, calls, state = _bar_stub(side=-1, avg_px_open=100.0)
    _run(stub, state, _bar(109.99, 100.0, 105.0))
    assert _orders(calls) == []
    _run(stub, state, _bar(110.0, 100.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, state = _bar_stub(side=1, positions=[])
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
