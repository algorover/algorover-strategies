from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.moving_average_crossover.strategy import MovingAverageCrossoverConfig
from strategies.moving_average_crossover.strategy import SignalDirection
from strategies.moving_average_crossover.strategy import should_exit
from strategies.moving_average_crossover.strategy import signal_direction
from strategies.moving_average_crossover.strategy import stop_loss_hit


class MovingAverageCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = MovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=4,
            medium_period=8,
            slow_period=20,
            warmup_days=1,
        )

        self.assertEqual(config.fast_period, 4)
        self.assertEqual(config.medium_period, 8)
        self.assertEqual(config.slow_period, 20)

    def test_signal_direction_preserves_source_filters(self) -> None:
        self.assertIs(signal_direction(11.0, 10.0, 9.0, 8.0), SignalDirection.LONG)
        self.assertIs(signal_direction(9.0, 10.0, 8.0, 9.0), SignalDirection.SHORT)
        self.assertIsNone(signal_direction(11.0, 10.0, 8.0, 9.0))
        self.assertIsNone(signal_direction(9.0, 10.0, 9.0, 8.0))

    def test_exit_conditions_preserve_source_or_logic(self) -> None:
        self.assertTrue(should_exit(SignalDirection.LONG, 9.0, 10.0, 11.0, 10.0))
        self.assertTrue(should_exit(SignalDirection.LONG, 11.0, 10.0, 9.0, 10.0))
        self.assertFalse(should_exit(SignalDirection.LONG, 11.0, 10.0, 11.0, 10.0))
        self.assertTrue(should_exit(SignalDirection.SHORT, 11.0, 10.0, 9.0, 10.0))
        self.assertTrue(should_exit(SignalDirection.SHORT, 9.0, 10.0, 11.0, 10.0))
        self.assertFalse(should_exit(SignalDirection.SHORT, 9.0, 10.0, 9.0, 10.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = MovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            medium_period=strategy["medium_period"],
            slow_period=strategy["slow_period"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.medium_period)
        self.assertLess(config.medium_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.moving_average_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.MovingAverageCrossover
CfgCls = strategy_module.MovingAverageCrossoverConfig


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=10.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * _preset()['strategy']['order_fraction'] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 10.0 * _preset()['strategy']['order_fraction'] / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "moving-average-crossover"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"medium_period": 3}])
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
    # Legacy 1 HYPE at the 2026-05-22..2026-08-20 HYPEUSDT median daily close 61.133.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(61.133)
    assert notional >= 5.0  # venue minimum notional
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


def test_stop_loss_hit_uses_scaled_boundaries():
    assert stop_loss_hit(1, 90.0, 95.0, 100.0, 10.0)
    assert not stop_loss_hit(1, 90.01, 95.0, 100.0, 10.0)
    assert stop_loss_hit(-1, 100.0, 110.0, 100.0, 10.0)
    assert not stop_loss_hit(-1, 100.0, 109.99, 100.0, 10.0)
    assert not stop_loss_hit(0, 1.0, 1000.0, 100.0, 10.0)


class _Ema:
    def __init__(self, value):
        self.value = value
        self.initialized = True


def _bar_stub(*, side=0, pending=False, emas=(11.0, 10.0, 9.0), previous_slow=8.0,
              avg_px_open=100.0, positions=None):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        fast_ema=_Ema(emas[0]), medium_ema=_Ema(emas[1]), slow_ema=_Ema(emas[2]),
        previous_slow_ema=previous_slow, _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _update_indicators=lambda close: calls.append(("update",)),
        _indicators_initialized=lambda: True,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda d, price: calls.append(("enter", d, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_stop_triggered", "_enter_or_reverse",
                 "_close_position"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _orders(calls):
    return [c for c in calls if c[0] != "update"]


LONG, SHORT = strategy_module.SignalDirection.LONG, strategy_module.SignalDirection.SHORT


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("enter", LONG, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=-1, emas=(11.0, 10.0, 9.0), previous_slow=8.0)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (LONG, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (LONG, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (LONG, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", LONG, 100.0)


def test_source_ema_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(side=1, emas=(9.0, 10.0, 9.0), previous_slow=8.0)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0)
    Cls.on_bar(stub, _bar(100.0, 90.01, 95.0))
    assert _orders(calls) == []
    Cls.on_bar(stub, _bar(100.0, 90.0, 95.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", LONG, 95.5)


def test_short_stop_touch_closes():
    stub, calls, _ = _bar_stub(side=-1, emas=(9.0, 10.0, 8.0), previous_slow=9.0)
    Cls.on_bar(stub, _bar(110.0, 100.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[])
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
