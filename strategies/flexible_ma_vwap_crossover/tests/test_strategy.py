import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.flexible_ma_vwap_crossover import FlexibleMaVwapCrossover
from strategies.flexible_ma_vwap_crossover import FlexibleMaVwapCrossoverConfig
from strategies.flexible_ma_vwap_crossover.strategy import _dual_cross_signal
from strategies.flexible_ma_vwap_crossover.strategy import _RollingCloseVwap
from strategies.flexible_ma_vwap_crossover.strategy import _RollingMean


class FlexibleMaVwapCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = FlexibleMaVwapCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            vwap_length=14,
            stop_loss_percent=1.0,
            take_profit_percent=2.0,
        )
        strategy = FlexibleMaVwapCrossover(config)
        self.assertEqual(strategy.config.fast_length, 9)
        self.assertEqual(strategy.config.slow_length, 21)
        self.assertEqual(strategy.config.vwap_length, 14)
        self.assertEqual(strategy.config.stop_loss_percent, 1.0)
        self.assertEqual(strategy.config.take_profit_percent, 2.0)

    def test_rolling_helpers_match_source_formulas(self):
        moving_average = _RollingMean(2)
        moving_average.update(8.0)
        moving_average.update(12.0)
        self.assertEqual(moving_average.value, 10.0)
        moving_average.update(16.0)
        self.assertEqual(moving_average.value, 14.0)

        vwap = _RollingCloseVwap(2)
        vwap.update(10.0, 2.0)
        vwap.update(14.0, 1.0)
        self.assertAlmostEqual(vwap.value, 34.0 / 3.0)
        vwap.update(20.0, 3.0)
        self.assertAlmostEqual(vwap.value, 18.5)

    def test_signal_requires_both_crosses_on_the_same_bar(self):
        self.assertEqual(_dual_cross_signal(9.0, 10.0, 10.0, 12.0, 11.0, 11.5), 1)
        self.assertEqual(_dual_cross_signal(11.0, 10.0, 10.5, 9.0, 10.0, 9.5), -1)
        self.assertEqual(_dual_cross_signal(9.0, 10.0, 8.0, 11.0, 10.0, 9.0), 0)
        self.assertEqual(_dual_cross_signal(None, None, None, 11.0, 10.0, 9.0), 0)

    def test_exit_levels_preserve_source_percentages_and_initial_state(self):
        config = FlexibleMaVwapCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stop_loss_percent=1.0,
            take_profit_percent=2.0,
        )
        strategy = FlexibleMaVwapCrossover(config)
        strategy._set_exit_levels(100.0)
        self.assertEqual(strategy._stop_price, 99.0)
        self.assertEqual(strategy._take_profit_price, 102.0)
        self.assertFalse(strategy._exit_armed)
        self.assertTrue(strategy._exit_hit(high=102.0, low=100.0))
        self.assertTrue(strategy._exit_hit(high=101.0, low=99.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = FlexibleMaVwapCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_length=strategy_data["fast_length"],
            slow_length=strategy_data["slow_length"],
            vwap_length=strategy_data["vwap_length"],
            stop_loss_percent=strategy_data["stop_loss_percent"],
            take_profit_percent=strategy_data["take_profit_percent"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.fast_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.vwap_length)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "flexible_ma_vwap_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, FlexibleMaVwapCrossover)
        self.assertIs(descriptor.config_cls, FlexibleMaVwapCrossoverConfig)


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _OrderSide

from strategies.flexible_ma_vwap_crossover import strategy as _module
from strategies.flexible_ma_vwap_crossover.strategy import FlexibleMaVwapCrossover as _Strategy
from strategies.flexible_ma_vwap_crossover.strategy import FlexibleMaVwapCrossoverConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "flexible-ma-vwap-crossover"
_SIZER = "_qty"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    assert "notional_fraction" not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["shorting_required"] is False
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
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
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
    assert len(calls) == 1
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


def _hbar(*, open_=100.0, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: 1.0),
        ts_event=0,
        ts_init=0,
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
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
    for name, value in {**_BASE_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _BASE_ATTRS():
    return {"_advance": lambda bar, emit_signal: 0, "_pending_reversal": None,
            "_exit_pending": False, "_exit_armed": False, "_stop_price": 0.0, "_take_profit_price": 0.0}


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _signals(long=False, short=False):
    return {"_advance": lambda bar, emit_signal: (1 if long else -1 if short else 0) if emit_signal else 0}


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=_signals(long=True))
    strategy.on_bar(_hbar(low=90.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_hbar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_stop_near_miss_does_not_close():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_hbar(high=109.99, low=98.0))
    assert calls == []
    strategy.on_bar(_hbar(high=110.0, low=98.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_without_fill_record_rebuilds_stop_from_average():
    # No strategy-local stop state exists: the stop is always derived from avg_px_open.
    strategy, calls, _ = _harness(long=True, avg=200.0)
    strategy.on_bar(_hbar(low=180.01, high=205.0, close=200.0))
    assert calls == []
    strategy.on_bar(_hbar(low=180.0, high=205.0, close=190.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, state = _harness(short=True, avg=0.0)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_signals(short=True))
    strategy._exit_pending = True
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_signals(long=True))
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_signals(long=True))
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_long_only_never_opens_short():
    strategy, calls, _ = _harness(attrs=_signals(short=True))
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert all(order.order_side == _OrderSide.BUY for order in _submitted(calls))
    assert not hasattr(_Strategy, "_reverse")


def test_v3_existing_long_blocks_second_opening():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_signals(long=True))
    strategy.on_bar(_hbar(high=101.0, low=99.0, close=100.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stale_flip_dropped_and_stop_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_armed_target_closes_first_and_defers_same_bar_buy():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=_signals(long=True))
    strategy._exit_armed, strategy._stop_price, strategy._take_profit_price = True, 99.0, 102.0
    strategy.on_bar(_hbar(high=102.0, low=100.0, close=101.0))
    assert calls == [("close", "TEST", True)]
    assert strategy._pending_reversal == (_OrderSide.BUY, 101.0)
    getattr(strategy, _SIZER).assert_not_called()
    state.long, state.positions = False, []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(101.0)


def test_v3_source_stop_percent_bounds_validated():
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(stop_loss_percent=0.001))
