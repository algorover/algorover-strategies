from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ftl_range_filter_x2_ema_uo import FtlRangeFilterX2EmaUo
from strategies.ftl_range_filter_x2_ema_uo import FtlRangeFilterX2EmaUoConfig
from strategies.ftl_range_filter_x2_ema_uo.strategy import PineEma
from strategies.ftl_range_filter_x2_ema_uo.strategy import RangeFilter
from strategies.ftl_range_filter_x2_ema_uo.strategy import SignalEngine
from strategies.ftl_range_filter_x2_ema_uo.strategy import UltimateOscillator


def create_engine(**overrides) -> SignalEngine:
    """Return a signal engine configured with FMZ defaults and selected overrides."""
    values = {
        "leading_period": 30,
        "leading_multiplier": 2.6,
        "trigger_period": 48,
        "trigger_multiplier": 3.4,
        "ema_length": 144,
        "uo_fast_length": 7,
        "uo_middle_length": 14,
        "uo_slow_length": 28,
        "overbought_level": 60.0,
        "oversold_level": 40.0,
        "long_when_not_overbought": True,
        "long_only_above_ema": True,
        "short_when_not_oversold": True,
        "short_only_below_ema": True,
    }
    values.update(overrides)
    return SignalEngine(**values)


class IndicatorTest(unittest.TestCase):
    def test_pine_ema_seeds_with_first_non_missing_value(self) -> None:
        ema = PineEma(3)
        self.assertEqual(ema.update(2.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_range_filter_tracks_direction_counts(self) -> None:
        indicator = RangeFilter(2, 1.0)
        self.assertIsNone(indicator.update(10.0))
        rising = indicator.update(12.0)
        self.assertIsNotNone(rising)
        self.assertGreater(rising[1], 0)  # type: ignore[index]
        falling = indicator.update(5.0)
        self.assertIsNotNone(falling)
        self.assertGreater(falling[2], 0)  # type: ignore[index]

    def test_ultimate_oscillator_waits_for_slow_window(self) -> None:
        oscillator = UltimateOscillator(2, 3, 4)
        values = [oscillator.update(11.0 + index, 9.0 + index, 10.0 + index) for index in range(4)]
        self.assertTrue(all(value is None for value in values))
        self.assertIsNotNone(oscillator.update(15.0, 13.0, 14.0))


class SignalEngineTest(unittest.TestCase):
    def test_unfiltered_direction_flip_emits_long_and_short(self) -> None:
        engine = create_engine(
            leading_period=2,
            trigger_period=2,
            trigger_multiplier=0.1,
            ema_length=2,
            uo_fast_length=2,
            uo_middle_length=3,
            uo_slow_length=4,
            long_when_not_overbought=False,
            long_only_above_ema=False,
            short_when_not_oversold=False,
            short_only_below_ema=False,
        )
        directions = []
        closes = [20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 20.0, 25.0, 30.0, 15.0, 10.0]
        for close in closes:
            decision = engine.update(close, close + 1.0, close - 1.0, close)
            if decision.direction is not None:
                directions.append(decision.direction)
        self.assertEqual(directions, ["SHORT", "LONG", "SHORT"])

    def test_default_uo_filter_rejects_missing_oscillator_on_flip(self) -> None:
        engine = create_engine(leading_period=2, trigger_period=2, ema_length=2)
        engine.update(20.0, 21.0, 19.0, 20.0)
        engine.update(10.0, 11.0, 9.0, 10.0)
        decision = engine.update(20.0, 21.0, 19.0, 20.0)
        self.assertIsNone(decision.direction)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = FtlRangeFilterX2EmaUoConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.leading_period, 30)
        self.assertEqual(config.leading_multiplier, 2.6)
        self.assertEqual(config.trigger_period, 48)
        self.assertEqual(config.trigger_multiplier, 3.4)
        self.assertEqual(config.ema_length, 144)
        self.assertEqual((config.uo_fast_length, config.uo_middle_length, config.uo_slow_length), (7, 14, 28))
        self.assertEqual((config.overbought_level, config.oversold_level), (60.0, 40.0))
        self.assertTrue(config.long_when_not_overbought)
        self.assertTrue(config.long_only_above_ema)
        self.assertTrue(config.short_when_not_oversold)
        self.assertTrue(config.short_only_below_ema)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source two-hour timeframe"):
            FtlRangeFilterX2EmaUo(
                FtlRangeFilterX2EmaUoConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )


if __name__ == "__main__":
    unittest.main()


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ftl_range_filter_x2_ema_uo import strategy as _module
from strategies.ftl_range_filter_x2_ema_uo.strategy import FtlRangeFilterX2EmaUo as _Strategy
from strategies.ftl_range_filter_x2_ema_uo.strategy import FtlRangeFilterX2EmaUoConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ftl-range-filter-x2-ema-uo"
_SIZER = "_qty"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = _InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = _BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    for legacy in ("notional_fraction", "quantity", "trade_size", "trade_quantity"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.05},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def _sizing_strategy(**config):
    values = dict(
        instrument_id="TEST-PERP.BINANCE",
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_equivalent_leverage=5.0,
        max_total_exposure_fraction=0.4,
    )
    values.update(config)
    return _NS(
        config=_NS(**values),
        portfolio=object(),
        cache=object(),
        instrument=_NS(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


@_pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_v3_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    quantity = _size(_sizing_strategy(leverage=leverage))
    assert float(quantity) == _pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0), abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    assert event["context"]["target_notional"] == _pytest.approx(30000.0 * leverage)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == _SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    attributes = {node.attr for node in _ast.walk(tree) if isinstance(node, _ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# ------------------------------------------------------------ order-path harness


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: close if open_ is None else open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: 100.0),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    defaults = _v3_config()
    cfg = {field: getattr(defaults, field) for field in _Config.__struct_fields__}
    cfg.update(instrument_id="TEST", bar_type="signal")
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, make_qty=lambda value, round_down=False: value,
                       multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
            order=lambda ident: None,
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", is_closed=False, **kw),
            stop_market=lambda **kw: _NS(kind="stop", is_closed=False, **kw),
            limit=lambda **kw: _NS(kind="limit", is_closed=False, **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


def _harness_attrs():
    return {"_pending_reversal": None, "_exit_pending": False, "_update_signal": lambda *args, **kwargs: _NS(direction=None)}


def _long_signal():
    return {"_update_signal": lambda *args, **kwargs: _NS(direction="LONG")}


def _short_signal():
    return {"_update_signal": lambda *args, **kwargs: _NS(direction="SHORT")}


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    assert strategy._pending_reversal == (_OrderSide.SELL, 105.0)
    state.orders = [object()]
    _flatten(state)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL


def test_v3_latch_blocks_entry_and_pending_reversal():
    strategy, calls, state = _harness(open_orders=[object()], attrs=_long_signal())
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert strategy._exit_pending is True  # an order is still working
    strategy._pending_reversal = (_OrderSide.BUY, 105.0)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_percent_stop_from_average_fill_latches_until_flat():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=100.0 - pct + 0.01, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=100.0 - pct, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy._update_signal = _short_signal()["_update_signal"]
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_percent_stop_uses_bar_high():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=100.0 + pct - 0.01, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=99.0, high=100.0 + pct, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_uses_average_fill_stop_or_fails_closed():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, _ = _harness(short=True, avg=100.0)  # no strategy-local state after restart
    strategy.on_bar(_v3_bar(low=100.0, high=100.0 + pct + 1.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, avg=0.0)
    strategy.on_bar(_v3_bar(low=100.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
