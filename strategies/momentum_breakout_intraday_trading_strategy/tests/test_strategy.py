from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakout_intraday_trading_strategy import __all__
from strategies.momentum_breakout_intraday_trading_strategy.strategy import MomentumBreakoutIntradayTradingStrategy
from strategies.momentum_breakout_intraday_trading_strategy.strategy import MomentumBreakoutIntradayTradingStrategyConfig
from strategies.momentum_breakout_intraday_trading_strategy.strategy import SignalValues
from strategies.momentum_breakout_intraday_trading_strategy.strategy import _SignalEngine
from strategies.momentum_breakout_intraday_trading_strategy.strategy import entry_direction


class SignalTest(unittest.TestCase):
    def test_long_signal_preserves_all_fmz_thresholds(self) -> None:
        values = SignalValues(101.0, 100.0, 0.49, -0.09, 0.01, 20.01, 40.01)
        self.assertEqual(entry_direction(values), OrderSide.BUY)

    def test_short_signal_preserves_all_fmz_thresholds(self) -> None:
        values = SignalValues(99.0, 100.0, -0.49, -0.01, -0.01, 20.01, 59.99)
        self.assertEqual(entry_direction(values), OrderSide.SELL)

    def test_thresholds_are_strict(self) -> None:
        values = SignalValues(101.0, 100.0, 0.5, -0.09, 0.01, 20.01, 40.01)
        self.assertIsNone(entry_direction(values))

    def test_default_indicator_warmups_complete(self) -> None:
        engine = _SignalEngine(12, 26, 9, 14)
        for index in range(80):
            close = 100.0 + index * 0.2 + (index % 3) * 0.1
            engine.update(close + 0.5, close - 0.5, close)
        self.assertTrue(engine.initialized)


class ConfigTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = MomentumBreakoutIntradayTradingStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.source, "close")
        self.assertEqual(config.overbought, 80.0)
        self.assertEqual(config.oversold, 20.0)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.adx_length, 14)
        self.assertEqual(config.stop_loss_distance, 0.3)
        self.assertEqual(config.take_profit_distance, 0.3)
        self.assertEqual(config.min_bars_between_trades, 10)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MomentumBreakoutIntradayTradingStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.oversold, config.overbought)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "MomentumBreakoutIntradayTradingStrategy",
                "MomentumBreakoutIntradayTradingStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(MomentumBreakoutIntradayTradingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(MomentumBreakoutIntradayTradingStrategy, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "momentum_breakout_intraday_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumBreakoutIntradayTradingStrategyConfig)
        self.assertIs(descriptor.strategy_cls, MomentumBreakoutIntradayTradingStrategy)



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

from strategies.momentum_breakout_intraday_trading_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakoutIntradayTradingStrategy
_CFG = _module.MomentumBreakoutIntradayTradingStrategyConfig
_SLUG = "momentum-breakout-intraday-trading-strategy"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.00061133
_STOP_PARAMS = ("stop_loss_pct", "stop_loss_distance")
_INVALID = [{"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss_distance": 0.001}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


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
_BOUND = ("_stop_hit", "_latch_exit", "_is_in_position", "_risk_exit", "_cooldown_elapsed")


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    bar_type = _market_bar(1, 1, 1).bar_type
    stub = _NS(
        id="S-1", instrument=object(), bar_index=0, last_long_entry=None, last_short_entry=None,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        signals=_NS(initialized=True, values=lambda: None),
        _update_signals=lambda bar: None,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _run(stub, bar, side=None):
    with _patch.object(_module, "entry_direction", return_value=side):
        _CLS.on_bar(stub, bar)


def test_v3_entry_only_from_flat_with_cooldown():
    stub, calls, _ = _stub()
    _run(stub, _market_bar(101.0, 99.0, 100.0), _Side.SELL)
    assert _orders(calls) == [("enter", _Side.SELL, 100.0)]
    assert stub.last_short_entry == 1
    _run(stub, _market_bar(101.0, 99.0, 100.0), _Side.SELL)
    assert len(_orders(calls)) == 1  # cooldown
    stub2, calls2, _ = _stub(pending=True)
    _run(stub2, _market_bar(101.0, 99.0, 100.0), _Side.BUY)
    assert calls2 == []


def test_v3_next_evaluation_close_is_reduce_only_and_never_adds():
    stub, calls, _ = _stub(short=True)
    _run(stub, _market_bar(101.0, 99.0, 100.0), _Side.BUY)
    assert _orders(calls) == [("close", _INSTRUMENT, True)]


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    stub._is_in_position = lambda: False  # isolate the stop from the source time exit
    _run(stub, _market_bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _run(stub, _market_bar(101.0, edge, 100.0), _Side.BUY)
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 + _STOP_PCT) / 100.0
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    stub._is_in_position = lambda: False
    _run(stub, _market_bar(edge - 0.01, 99.0, 100.0))
    assert _orders(calls) == []
    _run(stub, _market_bar(edge, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _run(stub, _market_bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _run(stub2, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar(101.0, 99.0, 100.0), _Side.BUY)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _market_bar(101.0, 99.0, 100.0), _Side.BUY)
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)
