import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakthrough_atr_volatility_strategy import (
    MomentumBreakthroughAtrVolatilityStrategy,
    MomentumBreakthroughAtrVolatilityStrategyConfig,
)
from strategies.momentum_breakthrough_atr_volatility_strategy.strategy import (
    _SmaCrossWithSessionVwap,
    _barrier_exit,
    _entry_signals,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = MomentumBreakthroughAtrVolatilityStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            short_sma_period=50,
            long_sma_period=200,
            take_profit_ticks=5.0,
            stop_loss_ticks=3.0,
        )
        strategy = MomentumBreakthroughAtrVolatilityStrategy(config)
        self.assertEqual(config.short_sma_period, 50)
        self.assertEqual(config.long_sma_period, 200)
        self.assertIsInstance(strategy, MomentumBreakthroughAtrVolatilityStrategy)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MomentumBreakthroughAtrVolatilityStrategyConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_sma_period, config.long_sma_period)

    def test_signal_direction_and_daily_vwap_reset(self) -> None:
        signal = _SmaCrossWithSessionVwap(short_period=2, long_period=3)
        day = 1_750_032_000_000_000_000
        signal.update(3.0, 1.0, day)
        signal.update(2.0, 1.0, day + 60_000_000_000)
        signal.update(1.0, 1.0, day + 120_000_000_000)
        cross_up, _, vwap = signal.update(4.0, 1.0, day + 180_000_000_000)
        self.assertTrue(cross_up)
        self.assertGreater(vwap, 0.0)

        next_day = day + 86_400_000_000_000
        _, _, reset_vwap = signal.update(10.0, 2.0, next_day)
        self.assertEqual(reset_vwap, 10.0)

    def test_tick_barriers_support_both_sides(self) -> None:
        self.assertTrue(
            _barrier_exit(
                side=1,
                open_price=100.0,
                high=106.0,
                low=99.0,
                stop_price=97.0,
                take_profit_price=105.0,
            ),
        )
        self.assertTrue(
            _barrier_exit(
                side=-1,
                open_price=100.0,
                high=101.0,
                low=94.0,
                stop_price=103.0,
                take_profit_price=95.0,
            ),
        )

    def test_entry_signals_preserve_counter_vwap_direction(self) -> None:
        self.assertEqual(
            _entry_signals(cross_up=True, cross_down=False, vwap=101.0, close=100.0),
            (True, False),
        )
        self.assertEqual(
            _entry_signals(cross_up=False, cross_down=True, vwap=99.0, close=100.0),
            (False, True),
        )
        self.assertEqual(
            _entry_signals(cross_up=True, cross_down=False, vwap=99.0, close=100.0),
            (False, False),
        )

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "momentum_breakthrough_atr_volatility_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)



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

from strategies.momentum_breakthrough_atr_volatility_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakthroughAtrVolatilityStrategy
_CFG = _module.MomentumBreakthroughAtrVolatilityStrategyConfig
_SLUG = "momentum-breakthrough-atr-volatility-strategy"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.00061133
_STOP_PARAMS = ("stop_loss_ticks",)
_INVALID = [{"stop_loss_ticks": 0.5}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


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


_TICK = 0.01
_STOP_TICKS = _preset()["strategy"]["stop_loss_ticks"]
_TP_TICKS = _preset()["strategy"]["take_profit_ticks"]
_BOUND = ("_risk_exit", "_barrier_was_hit", "_set_barriers", "_clear_barriers", "_close_position",
          "_latch_exit", "on_position_closed", "on_order_canceled", "_try_deferred_entry",
          "_is_in_position")


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
          signal=(False, False, 100.0)):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending, "signal": signal}
    bar_type = _market_bar(1, 1, 1).bar_type
    stub = _NS(
        id="S-1", instrument=_NS(price_increment=_value(_TICK)), signal_bar_type=bar_type,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _entry_price=0.0, _stop_price=0.0, _take_profit_price=0.0, _side=0,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        _advance=lambda bar: (*state["signal"], bar.close.as_double()),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


_UP_LONG = (True, False, 101.0)     # cross up with VWAP above close -> long entry
_DOWN_SHORT = (False, True, 99.0)   # cross down with VWAP below close -> short entry


def _quiet(stub, price=100.0):
    # A bar inside both barriers of a position anchored at ``price``.
    return _market_bar(price + 0.5 * _TICK, price - 0.5 * _TICK, price, open_=price)


def test_v3_entry_from_flat_and_pending_blocks():
    stub, calls, _ = _stub(signal=_UP_LONG)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(signal=_DOWN_SHORT)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(signal=_UP_LONG, pending=True)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True, signal=_UP_LONG)
    stub._set_barriers(-1, 100.0)
    _CLS.on_bar(stub, _quiet(stub))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(None)  # still short
    assert not [c for c in calls if c[0] == "enter"]
    state.update(short=False, positions=[], pending=True)
    stub.on_order_canceled(None)
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_position_closed(None)
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_opposite_cross_closes_reduce_only_without_entry():
    stub, calls, _ = _stub(long=True, signal=(False, True, 101.0))
    stub._set_barriers(1, 100.0)
    _CLS.on_bar(stub, _quiet(stub))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_v3_tick_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, signal=_DOWN_SHORT)
    stub._set_barriers(1, 100.0)
    stop = 100.0 - _STOP_TICKS * _TICK
    _CLS.on_bar(stub, _market_bar(100.0, stop, stop, open_=100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_barriers_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(short=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _quiet(stub, 200.0))
    assert calls == [] and stub._side == -1
    assert stub._stop_price == _pytest.approx(200.0 + _STOP_TICKS * _TICK)
    _CLS.on_bar(stub, _market_bar(200.0 + _STOP_TICKS * _TICK, 200.0, 200.0, open_=200.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub2, _quiet(stub2))
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=_UP_LONG)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)
