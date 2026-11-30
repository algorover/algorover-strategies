from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.momentum_breakthrough_moving_average as strategy_package
from strategies.momentum_breakthrough_moving_average.strategy import MomentumBreakthroughMovingAverageConfig
from strategies.momentum_breakthrough_moving_average.strategy import MomentumBreakthroughSignal
from strategies.momentum_breakthrough_moving_average.strategy import PineEma
from strategies.momentum_breakthrough_moving_average.strategy import bracket_prices


def new_signal() -> MomentumBreakthroughSignal:
    """Return a short-window signal for focused direction and lifecycle tests."""
    return MomentumBreakthroughSignal(
        ema_period=2,
        volume_ema_period=3,
        volume_multiplier=1.5,
        stop_loss_pct=1.0,
        take_profit_pct=2.0,
    )


class IndicatorAndSignalTest(unittest.TestCase):
    def test_ema_uses_first_value_as_pine_seed(self) -> None:
        ema = PineEma(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)

    def test_high_volume_upward_cross_enters_long(self) -> None:
        signal = new_signal()
        signal.update(open_price=10.0, high=10.5, low=8.5, close=9.0, volume=10.0)
        decision = signal.update(open_price=9.0, high=12.0, low=8.5, close=12.0, volume=100.0)
        self.assertEqual(decision.enter_side, "LONG")
        self.assertAlmostEqual(decision.stop_price, 11.88)
        self.assertAlmostEqual(decision.take_profit_price, 12.24)

    def test_high_volume_downward_cross_enters_short(self) -> None:
        signal = new_signal()
        signal.update(open_price=9.0, high=12.5, low=8.5, close=12.0, volume=10.0)
        decision = signal.update(open_price=12.0, high=12.5, low=8.0, close=9.0, volume=100.0)
        self.assertEqual(decision.enter_side, "SHORT")
        self.assertEqual(decision.stop_price, 9.09)
        self.assertEqual(decision.take_profit_price, 8.82)

    def test_cross_without_source_volume_gate_does_not_enter(self) -> None:
        signal = new_signal()
        signal.update(open_price=10.0, high=10.5, low=8.5, close=9.0, volume=10.0)
        decision = signal.update(open_price=9.0, high=12.0, low=8.5, close=12.0, volume=10.0)
        self.assertIsNone(decision.enter_side)

    def test_source_percentage_brackets_cover_both_sides(self) -> None:
        self.assertEqual(
            bracket_prices(entry_price=100.0, side="LONG", stop_loss_pct=1.0, take_profit_pct=2.0),
            (99.0, 102.0),
        )
        self.assertEqual(
            bracket_prices(entry_price=100.0, side="SHORT", stop_loss_pct=1.0, take_profit_pct=2.0),
            (101.0, 98.0),
        )

    def test_long_stop_and_short_take_profit_close_positions(self) -> None:
        signal = new_signal()
        signal.side = "LONG"
        signal.stop_price = 99.0
        signal.take_profit_price = 102.0
        self.assertTrue(
            signal.update(open_price=100.0, high=101.0, low=98.0, close=100.0, volume=10.0).close_long,
        )
        signal.side = "SHORT"
        signal.stop_price = 101.0
        signal.take_profit_price = 98.0
        self.assertTrue(
            signal.update(open_price=100.0, high=100.5, low=97.0, close=100.0, volume=10.0).close_short,
        )

    def test_warmup_updates_cross_state_without_trading(self) -> None:
        signal = new_signal()
        signal.update(
            open_price=10.0,
            high=10.5,
            low=8.5,
            close=9.0,
            volume=10.0,
            trading_enabled=False,
        )
        decision = signal.update(
            open_price=9.0,
            high=12.0,
            low=8.5,
            close=12.0,
            volume=40.0,
            trading_enabled=False,
        )
        self.assertIsNone(decision.enter_side)
        self.assertIsNone(signal.side)


class ConfigurationAndPackageTest(unittest.TestCase):
    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = MomentumBreakthroughMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            signal_bar_spec="3-MINUTE-LAST-INTERNAL",
            ema_period=458,
            volume_ema_period=21,
            volume_multiplier=1.5,
            stop_loss_pct=1.0,
            take_profit_pct=2.0,
            warmup_days=1,
        )
        self.assertEqual(config.ema_period, 458)
        self.assertEqual(config.volume_ema_period, 21)
        self.assertEqual(config.volume_multiplier, 1.5)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(strategy_package.__file__).parent / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        config = MomentumBreakthroughMovingAverageConfig(
            **{
                **strategy_config,
                "instrument_id": InstrumentId.from_str(strategy_config["instrument_id"]),
                "bar_type": BarType.from_str(strategy_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.spec.timedelta, BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        ).spec.timedelta)
        self.assertGreaterEqual(config.warmup_days * 24 * 60 // 3, config.ema_period)

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_discovery_resolves_local_package(self) -> None:
        descriptor = resolve_strategy(
            "momentum_breakthrough_moving_average",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, strategy_package.MomentumBreakthroughMovingAverage)
        self.assertIs(
            descriptor.config_cls,
            strategy_package.MomentumBreakthroughMovingAverageConfig,
        )



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.momentum_breakthrough_moving_average import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakthroughMovingAverage
_CFG = _module.MomentumBreakthroughMovingAverageConfig
_SLUG = "momentum-breakthrough-moving-average"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.00061133
_STOP_PARAMS = ("stop_loss_pct",)
_INVALID = [{"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    # Scale the budget so the rounded quantity is well above the 0.01 step.
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high, low, close, open_=None, volume=1.0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=0)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_BOUND = ("_sync_bracket", "_latch_exit", "_is_in_position", "_reverse_to", "_try_deferred_entry",
          "on_position_closed", "on_order_canceled", "_update_signal")


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
          decision=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    bar_type = _market_bar(1, 1, 1).bar_type
    cfg = _preset()["strategy"]
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type,
        config=_NS(**{**cfg, "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        signal=_module.MomentumBreakthroughSignal(
            ema_period=cfg["ema_period"], volume_ema_period=cfg["volume_ema_period"],
            volume_multiplier=cfg["volume_multiplier"], stop_loss_pct=cfg["stop_loss_pct"],
            take_profit_pct=cfg["take_profit_pct"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    if decision is not None:
        stub._update_signal = lambda bar, trading_enabled: decision
    return stub, calls, state


_LONG = _module.SignalDecision(enter_side="LONG")
_SHORT = _module.SignalDecision(enter_side="SHORT")
_NONE = _module.SignalDecision()


def test_v3_entry_from_flat_same_side_and_pending():
    stub, calls, _ = _stub(decision=_SHORT)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(long=True, decision=_LONG)
    stub.signal.side, stub.signal.stop_price, stub.signal.take_profit_price = "LONG", 1.0, 1e9
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _stub(pending=True, decision=_LONG)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, decision=_LONG)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(None)
    assert not [c for c in calls if c[0] == "enter"]
    state.update(short=False, positions=[], pending=True)
    stub.on_order_canceled(None)
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_position_closed(None)
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_bracket_exit_closes_reduce_only_and_latches_without_entry():
    stub, calls, _ = _stub(long=True, decision=_module.SignalDecision(close_long=True, enter_side="SHORT"))
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_bracket_rebuilt_from_average_entry_and_stops():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    assert stub.signal.side is None
    _CLS.on_bar(stub, _market_bar(200.5, 199.5, 200.0, open_=200.0, volume=1.0))
    assert calls == []
    assert stub.signal.side == "LONG"
    assert stub.signal.stop_price == _pytest.approx(200.0 * (1 - _STOP_PCT / 100.0))
    stop = stub.signal.stop_price
    _CLS.on_bar(stub, _market_bar(200.0, stop, stop, open_=200.0, volume=1.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(short=True, open_positions=[], decision=_NONE)
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, decision=_LONG)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)
