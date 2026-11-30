from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_dual_sma_trend_following.strategy import DualSmaSignalState
from strategies.dynamic_dual_sma_trend_following.strategy import DynamicDualSmaTrendFollowing
from strategies.dynamic_dual_sma_trend_following.strategy import DynamicDualSmaTrendFollowingConfig
from strategies.dynamic_dual_sma_trend_following.strategy import ProtectionState


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_config(**overrides) -> DynamicDualSmaTrendFollowingConfig:
    """Build an explicit FMZ-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "sma_period": 20,
        "initial_tp_percent": 5.0,
        "trailing_sl_percent": 1.0,
        "slope_threshold": 0.05,
        "warmup_days": 25,
        "initial_capital": 100000.0,
        "order_fraction": 1.0,
        "max_total_exposure_fraction": 1.0,
    }
    values.update(overrides)
    return DynamicDualSmaTrendFollowingConfig(**values)


class DualSmaSignalStateTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = DynamicDualSmaTrendFollowing(make_config())
        self.assertEqual(strategy.config.sma_period, 20)
        self.assertEqual(strategy.config.initial_tp_percent, 5.0)
        self.assertEqual(strategy.config.trailing_sl_percent, 1.0)
        self.assertEqual(strategy.config.slope_threshold, 0.05)

    def test_buy_uses_current_high_sma_and_five_bar_slope(self) -> None:
        state = DualSmaSignalState(sma_period=2, slope_threshold=0.05)
        bars = [
            (10.0, 9.0, 9.5),
            (10.0, 9.0, 9.5),
            (10.0, 9.0, 9.5),
            (10.0, 9.0, 9.5),
            (10.0, 9.0, 9.5),
            (10.0, 9.0, 9.5),
            (12.0, 9.0, 11.5),
        ]
        signal = None
        for bar in bars:
            signal = state.update(*bar)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertTrue(signal.buy)
        self.assertFalse(signal.sell)
        self.assertEqual(signal.sma_high, 11.0)

    def test_sell_uses_current_low_sma_and_five_bar_slope(self) -> None:
        state = DualSmaSignalState(sma_period=2, slope_threshold=0.05)
        bars = [
            (11.0, 10.0, 10.5),
            (11.0, 10.0, 10.5),
            (11.0, 10.0, 10.5),
            (11.0, 10.0, 10.5),
            (11.0, 10.0, 10.5),
            (11.0, 10.0, 10.5),
            (11.0, 8.0, 8.5),
        ]
        signal = None
        for bar in bars:
            signal = state.update(*bar)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertFalse(signal.buy)
        self.assertTrue(signal.sell)
        self.assertEqual(signal.sma_low, 9.0)


class ProtectionStateTests(unittest.TestCase):
    def test_long_levels_use_entry_and_signal_close(self) -> None:
        state = ProtectionState(initial_tp_percent=5.0, trailing_sl_percent=1.0)
        state.refresh("long", entry_price=100.0, signal_close=102.0)
        self.assertEqual(state.take_profit, 105.0)
        self.assertAlmostEqual(state.stop, 100.98)
        self.assertFalse(state.triggered(high=104.9, low=101.0))
        self.assertTrue(state.triggered(high=105.0, low=101.0))

    def test_short_levels_and_refresh_match_source_direction(self) -> None:
        state = ProtectionState(initial_tp_percent=5.0, trailing_sl_percent=1.0)
        state.refresh("short", entry_price=100.0, signal_close=98.0)
        self.assertEqual(state.take_profit, 95.0)
        self.assertEqual(state.stop, 98.98)
        self.assertTrue(state.triggered(high=98.0, low=95.0))
        state.refresh("short", entry_price=100.0, signal_close=96.0)
        self.assertAlmostEqual(state.stop, 96.96)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicDualSmaTrendFollowingConfig(**strategy_values)
        DynamicDualSmaTrendFollowing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, config.sma_period + 5)

    def test_local_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_dual_sma_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DynamicDualSmaTrendFollowingConfig)
        self.assertIs(descriptor.strategy_cls, DynamicDualSmaTrendFollowing)

    def test_invalid_risk_and_warmup_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DynamicDualSmaTrendFollowing(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            DynamicDualSmaTrendFollowing(make_config(warmup_days=24))


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dynamic_dual_sma_trend_following import strategy as _module
from strategies.dynamic_dual_sma_trend_following.strategy import DynamicDualSmaTrendFollowing as _Strategy
from strategies.dynamic_dual_sma_trend_following.strategy import DynamicDualSmaTrendFollowingConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "dynamic-dual-sma-trend-following"
_SIZER = "_position_quantity"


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
    config = _v3_config()
    _Strategy(config)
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
    assert definitions["trailing_sl_percent"]["constraints"]["minimum"] > 0
    assert profile_check(manifest)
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
        {"order_fraction": 1.2},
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


def _bar(*, open_=100.0, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), stop_loss_pct=10.0,
             attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            order=lambda client_order_id: None,
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_HARNESS_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def profile_check(manifest):
    profile = manifest["execution_profile"]
    return manifest["taxonomy"]["directionality"] == "long_short" and profile["shorting_required"]


from nautilus_trader.model.enums import OrderSide as _OrderSide

from strategies.dynamic_dual_sma_trend_following.strategy import DualSmaSignal as _Signal
from strategies.dynamic_dual_sma_trend_following.strategy import ProtectionState as _Protection


def _HARNESS_ATTRS():
    return {
        "signal_state": _NS(update=lambda high, low, close: None, reset=lambda: None),
        "protection": _Protection(5.0, 1.0),
        "_pending_entry_close": None,
        "_pending_reversal": None,
        "_exit_pending": False,
    }


def _with_signal(buy=False, sell=False):
    signal = _Signal(sma_high=0.0, sma_low=0.0, buy=buy, sell=sell)
    return {"signal_state": _NS(update=lambda high, low, close: signal)}


def test_v3_protection_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_bar(low=90.0, high=101.0, close=100.0))  # close-derived stop 99
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=100.0, high=101.0, close=100.0))  # still open: keep closing
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._position_quantity.assert_not_called()


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_with_signal(buy=True))
    strategy._exit_pending = True
    strategy.on_bar(_bar())
    strategy._position_quantity.assert_not_called()
    assert _submitted(calls) == []


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_with_signal(buy=True))
    strategy.on_bar(_bar(close=105.0))
    strategy._position_quantity.assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_with_signal(sell=True))
    strategy.on_bar(_bar())
    strategy._position_quantity.assert_not_called()
    assert _submitted(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=104.0, attrs=_with_signal(buy=True))
    strategy.on_bar(_bar(low=100.0, high=104.5, close=104.0))
    assert calls == [("close", "TEST", True)]
    strategy._position_quantity.assert_not_called()
    assert strategy._pending_reversal == ("long", 104.0)
    strategy.on_order_canceled(object())
    strategy._position_quantity.assert_not_called()
    state.short, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    strategy._position_quantity.assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    strategy._position_quantity.assert_called_once_with(104.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None


def test_v3_stale_reversal_dropped_and_stop_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = ("short", 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_restart_without_strategy_record_latches_instead_of_raising():
    strategy, calls, state = _harness(long=True, attrs=_with_signal(buy=True))
    state.positions = []  # net long in portfolio but no strategy position record
    strategy.on_bar(_bar(low=100.0, high=101.0, close=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    state.long = False
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")] and strategy._exit_pending is False
    strategy._position_quantity.assert_not_called()
    # With a record, the missing protection is rebuilt from avg_px_open and later triggers.
    rebuilt, rebuilt_calls, _ = _harness(short=True, avg=200.0)
    rebuilt.on_bar(_bar(low=199.0, high=200.5, close=200.0))  # stop 202, target 190
    assert rebuilt_calls == [] and rebuilt.protection.stop == 202.0
    rebuilt.on_bar(_bar(low=199.0, high=202.5, close=201.0))
    assert rebuilt_calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
