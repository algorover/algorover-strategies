import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ichimoku_cloud_macd_stochastic_trend import (
    IchimokuCloudMacdStochasticTrend,
    IchimokuCloudMacdStochasticTrendConfig,
)
from strategies.ichimoku_cloud_macd_stochastic_trend.strategy import _entry_signals


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(close: float, index: int) -> Bar:
    timestamp = (index + 1) * 14_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 2:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = IchimokuCloudMacdStochasticTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            conversion_length=9,
            base_length=26,
            span_b_length=52,
            displacement=26,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            macd_oscillator_sma=False,
            macd_signal_sma=False,
            stochastic_k_length=5,
            stochastic_k_smoothing=3,
            stochastic_d_smoothing=3,
            atr_length=8,
            stop_atr_multiple=1.0,
            take_profit_atr_multiple=1.0,
            atr_smoothing="RMA",
            position_side="Both",
            moving_average_length=100,
        )
        strategy = IchimokuCloudMacdStochasticTrend(config)
        self.assertEqual(strategy.config.position_side, "Both")

    def test_source_signal_direction_and_threshold_crosses(self):
        long_signal = _entry_signals(
            previous_k=20.0,
            current_k=21.0,
            macd=1.0,
            close=110.0,
            moving_average=100.0,
            lead_line_1=101.0,
            lead_line_2=102.0,
        )
        short_signal = _entry_signals(
            previous_k=80.0,
            current_k=79.0,
            macd=-1.0,
            close=90.0,
            moving_average=100.0,
            lead_line_1=99.0,
            lead_line_2=98.0,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))

    def test_atr_brackets_preserve_long_and_short_direction(self):
        strategy = IchimokuCloudMacdStochasticTrend(
            IchimokuCloudMacdStochasticTrendConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        strategy._set_brackets(100.0, 5.0, is_long=True)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (95.0, 105.0))
        strategy._set_brackets(100.0, 5.0, is_long=False)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (105.0, 95.0))

    def test_indicator_warmup_smoke(self):
        strategy = IchimokuCloudMacdStochasticTrend(
            IchimokuCloudMacdStochasticTrendConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        result = (False, False, None)
        for index in range(130):
            result = strategy._advance(_bar(50000.0 + index * 10.0, index), trade=False)
        self.assertIsNotNone(result[2])
        self.assertEqual(len(strategy._lead_2_history), 26)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_config = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy_config.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_config.pop("bar_type"))
        config = IchimokuCloudMacdStochasticTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_config,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self):
        descriptor = resolve_strategy("ichimoku_cloud_macd_stochastic_trend", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, IchimokuCloudMacdStochasticTrend)
        self.assertIs(descriptor.config_cls, IchimokuCloudMacdStochasticTrendConfig)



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

from strategies.ichimoku_cloud_macd_stochastic_trend import strategy as _module
from strategies.ichimoku_cloud_macd_stochastic_trend.strategy import IchimokuCloudMacdStochasticTrend as _Strategy
from strategies.ichimoku_cloud_macd_stochastic_trend.strategy import IchimokuCloudMacdStochasticTrendConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ichimoku-cloud-macd-stochastic-trend"
_SIZER = "_quantity"
_SHORTS = True
_MONDAY_NS = 1_754_870_400_000_000_000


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
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_atr_multiple"]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["shorting_supported"] is _SHORTS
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
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"position_side": "Neither"},
        {"stop_atr_multiple": 0.05},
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        ts_event=_MONDAY_NS,
        open=_NS(as_double=lambda: close),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


_ATR = 5.0


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), signal=(False, False),
             atr=_ATR, brackets=None):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders), signal=signal)
    strategy = _NS(
        config=_NS(instrument_id="TEST", bar_type="signal", position_side="Both",
                   stop_atr_multiple=1.0, take_profit_atr_multiple=1.5),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    strategy._atr = _NS(value=atr)
    strategy._advance = lambda bar, trade: (*state.signal, atr)
    strategy._pending_reversal = None
    strategy._exit_pending = False
    strategy._stop_price, strategy._take_profit_price = brackets or (0.0, 0.0)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


_SIGNAL_BAR = dict(low=104.5, high=105.0, close=105.0)
_QUIET_BAR = dict(low=99.0, high=101.0, close=100.0)


def test_v3_long_atr_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, brackets=(95.0, 107.5))
    strategy.on_bar(_v3_bar(low=95.0, high=100.0, close=96.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    assert strategy._stop_price == 0.0
    calls.clear()
    state.signal = (True, False)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    state.orders = [object()]
    calls.clear()
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_long_atr_stop_near_miss_keeps_position():
    strategy, calls, _ = _harness(long=True, brackets=(95.0, 107.5))
    strategy.on_bar(_v3_bar(low=95.01, high=107.49, close=100.0))
    assert ("close", "TEST", True) not in calls
    assert strategy._exit_pending is False


def test_v3_short_atr_stop_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, brackets=(105.0, 92.5))
    strategy.on_bar(_v3_bar(low=100.0, high=104.99, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=100.0, high=105.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_rebuilds_brackets_from_average_fill():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert (strategy._stop_price, strategy._take_profit_price) == (95.0, 107.5)
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=95.0, high=100.0, close=96.0))
    assert ("close", "TEST", True) in calls and strategy._exit_pending is True


def test_v3_restart_short_rebuilds_brackets_from_average_fill():
    strategy, _, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert (strategy._stop_price, strategy._take_profit_price) == (105.0, 92.5)


def test_v3_restart_without_atr_closes_through_latch():
    strategy, calls, _ = _harness(long=True, avg=100.0, atr=None)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_flat_signal_sets_brackets_and_sizes_one_opening():
    strategy, calls, _ = _harness(signal=(True, False))
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert (strategy._stop_price, strategy._take_profit_price) == (100.0, 112.5)


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], signal=(True, False))
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0, signal=(True, False), brackets=(95.0, 120.0))
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(signal=(True, False))
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()


@_pytest.mark.parametrize("held, signal, side, brackets", [
    ("short", (True, False), _OrderSide.BUY, (100.0, 112.5)),
    ("long", (False, True), _OrderSide.SELL, (110.0, 97.5)),
])
def test_v3_reversal_closes_first_and_opens_only_when_flat(held, signal, side, brackets):
    wide = (200.0, 1.0) if held == "short" else (1.0, 200.0)
    strategy, calls, state = _harness(**{held: True}, avg=105.0, signal=signal, brackets=wide)
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the old side is open
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == side
    assert (strategy._stop_price, strategy._take_profit_price) == brackets
    assert strategy._pending_reversal is None


def test_v3_stale_reversal_is_dropped_on_next_bar():
    strategy, calls, state = _harness(short=True, avg=105.0, signal=(True, False), brackets=(200.0, 1.0))
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    state.signal = (False, False)
    state.orders = [object()]
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    _flatten(state)
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
