import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.frvp_avwap_dynamic_stop import FrvpAvwapDynamicStop, FrvpAvwapDynamicStopConfig
from strategies.frvp_avwap_dynamic_stop.strategy import evaluate_signal


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = FrvpAvwapDynamicStopConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            avwap_length=50,
            frvp_length=100,
            rsi_length=14,
            rsi_overbought=70,
            rsi_oversold=30,
            ema_length=200,
            atr_multiplier=1.5,
            trail_stop_multiplier=2,
        )
        self.assertEqual(config.order_fraction, 0.10)
        self.assertEqual(config.macd_fast_length, 12)
        self.assertEqual(config.macd_slow_length, 26)
        self.assertEqual(config.macd_signal_length, 9)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.volume_sma_length, 20)

    def test_signal_direction_and_volume_filter(self) -> None:
        common = {
            "rsi_overbought": 70.0,
            "rsi_oversold": 30.0,
            "average_volume": 100.0,
        }
        long_signal = evaluate_signal(
            previous_close=99.0,
            previous_avwap=100.0,
            close=102.0,
            avwap=101.0,
            ema=98.0,
            rsi=55.0,
            macd_line=2.0,
            signal_line=1.0,
            volume=101.0,
            **common,
        )
        short_signal = evaluate_signal(
            previous_close=101.0,
            previous_avwap=100.0,
            close=98.0,
            avwap=99.0,
            ema=102.0,
            rsi=45.0,
            macd_line=-2.0,
            signal_line=-1.0,
            volume=101.0,
            **common,
        )
        filtered = evaluate_signal(
            previous_close=99.0,
            previous_avwap=100.0,
            close=102.0,
            avwap=101.0,
            ema=98.0,
            rsi=55.0,
            macd_line=2.0,
            signal_line=1.0,
            volume=100.0,
            **common,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))
        self.assertEqual(filtered, (False, False))

    def test_atr_exit_distances_preserve_source_multipliers(self) -> None:
        config = FrvpAvwapDynamicStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FrvpAvwapDynamicStop(config)
        strategy._set_exit_state(OrderSide.BUY, 100.0, 4.0)
        self.assertEqual(strategy._stop_price, 94.0)
        self.assertEqual(strategy._trail_distance, 8.0)
        strategy._set_exit_state(OrderSide.SELL, 100.0, 4.0)
        self.assertEqual(strategy._stop_price, 106.0)
        self.assertEqual(strategy._trail_distance, 8.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = FrvpAvwapDynamicStopConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.warmup_days * 24, config.ema_length)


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

from strategies.frvp_avwap_dynamic_stop import strategy as _module
from strategies.frvp_avwap_dynamic_stop.strategy import FrvpAvwapDynamicStop as _Strategy
from strategies.frvp_avwap_dynamic_stop.strategy import FrvpAvwapDynamicStopConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "frvp-avwap-dynamic-stop"
_SIZER = "_quantity"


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
    for name in ('atr_multiplier', 'trail_stop_multiplier'):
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
        {"atr_multiplier": 0.005},
        {"trail_stop_multiplier": 0.001},
        {"macd_fast_length": 30},
        {"rsi_oversold": 80.0},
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
    return {
        "_pending_reversal": None,
        "_exit_pending": False,
        "_advance": lambda *args, **kwargs: None,
        "_atr": _NS(value=4.0),
        "_stop_price": 0.0,
        "_trail_distance": 0.0,
        "_favorable_extreme": 0.0,
    }


def _long_signal():
    return {"_advance": lambda *args, **kwargs: (True, False, 4.0)}


def _short_signal():
    return {"_advance": lambda *args, **kwargs: (False, True, 4.0)}


def test_v3_flat_signal_sizes_one_opening_and_sets_atr_stop():
    strategy, calls, _ = _harness(attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL
    assert strategy._stop_price == _pytest.approx(105.0 + 4.0 * 1.5)


def test_v3_rejected_sizing_leaves_no_stop_state():
    strategy, calls, _ = _harness(attrs=_long_signal())
    getattr(strategy, _SIZER).return_value = None
    strategy.on_bar(_v3_bar())
    assert _submitted(calls) == [] and strategy._stop_price == 0.0


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_long_signal())
    strategy.on_bar(_v3_bar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    attrs = {**_short_signal(), "_stop_price": 90.0, "_trail_distance": 8.0, "_favorable_extreme": 100.0}
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=attrs)
    strategy.on_bar(_v3_bar(low=100.0, high=105.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    assert strategy._pending_reversal == (_OrderSide.SELL, 105.0, 4.0)
    state.orders = [object()]
    _flatten(state)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL
    assert strategy._stop_price == _pytest.approx(111.0)


def test_v3_atr_stop_latches_until_flat():
    attrs = {"_stop_price": 94.0, "_trail_distance": 8.0, "_favorable_extreme": 100.0}
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=attrs)
    strategy.on_bar(_v3_bar(low=94.0, high=100.0, close=95.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy._advance = _long_signal()["_advance"]
    strategy.on_bar(_v3_bar(low=100.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_rebuilds_atr_stop_from_average_fill():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=103.0, close=101.0))
    assert strategy._stop_price == _pytest.approx(106.0)
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=99.0, high=106.0, close=105.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_without_atr_fails_closed():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={"_atr": _NS(value=None)})
    strategy.on_bar(_v3_bar(low=99.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0, 4.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
