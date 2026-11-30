import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.enhanced_trend_following_ml import (
    EnhancedTrendFollowingMl,
    EnhancedTrendFollowingMlConfig,
)
from strategies.enhanced_trend_following_ml.strategy import _entry_signals, _pine_round


class StrategyTests(unittest.TestCase):
    def test_package_exports_one_config_and_one_strategy(self) -> None:
        self.assertTrue(issubclass(EnhancedTrendFollowingMlConfig, StrategyConfig))
        self.assertTrue(issubclass(EnhancedTrendFollowingMl, Strategy))

    def test_fmz_defaults_are_represented_by_explicit_config(self) -> None:
        config = EnhancedTrendFollowingMlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
            short_length=20,
            long_length=50,
            atr_period=14,
            stop_loss_multiplier=2.0,
            ml_confidence_threshold=0.5,
        )
        self.assertEqual(int(config.short_length), 20)
        self.assertEqual(int(config.long_length), 50)
        self.assertEqual(int(config.atr_period), 14)
        self.assertEqual(float(config.stop_loss_multiplier), 2.0)
        self.assertEqual(float(config.ml_confidence_threshold), 0.5)

    def test_rounded_rsi_confirms_cross_direction(self) -> None:
        self.assertEqual(_pine_round(0.49), 0)
        self.assertEqual(_pine_round(0.50), 1)
        self.assertEqual(
            _entry_signals(9.0, 10.0, 11.0, 10.0, 50.0, 0.5),
            (True, False),
        )
        self.assertEqual(
            _entry_signals(11.0, 10.0, 9.0, 10.0, 49.0, 0.5),
            (False, True),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = EnhancedTrendFollowingMlConfig(
            **{
                **strategy,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            },
        )
        self.assertGreater(int(config.short_length), 0)
        self.assertGreater(int(config.long_length), int(config.short_length))
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(bar_type))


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

from strategies.enhanced_trend_following_ml import strategy as _module
from strategies.enhanced_trend_following_ml.strategy import EnhancedTrendFollowingMl as _Strategy
from strategies.enhanced_trend_following_ml.strategy import EnhancedTrendFollowingMlConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "enhanced-trend-following-ml"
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
    for legacy in ("notional_fraction", "quantity", "order_quantity", "trade_size"):
        assert legacy not in strategy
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
    assert profile["benchmark_directionality"] == "long_short"
    assert manifest["taxonomy"]["directionality"] == "long_short"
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
    for item in manifest["limitations"] + manifest["capabilities"]:
        assert len(item) <= 256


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


def test_v3_preset_sizing_uses_budget_and_multiplier(capsys):
    preset = _v3_preset()["strategy"]
    strategy = _sizing_strategy(**{k: preset[k] for k in (
        "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
        "max_total_exposure_fraction")})
    quantity = _size(strategy)
    expected = preset["initial_capital"] * preset["leverage"] * preset["order_fraction"] / 200.0
    assert float(quantity) == _pytest.approx(expected, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"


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


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_multiplier": 0.05},
        {"ml_confidence_threshold": 1.5},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


# ------------------------------------------------------------ order-path harness


def _hbar(*, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, avg=100.0, record=True, open_orders=(), signals=None, atr=5.0):
    calls = []
    positions = []
    if (long or short) and record:
        positions.append(_NS(avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    cfg["bar_type"] = "signal"
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        instrument=object(),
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
        _atr=_NS(initialized=atr is not None, value=atr),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    strategy._exit_pending = False
    strategy._pending_reversal = None
    strategy._stop_price = 0.0
    strategy._advance = lambda bar: signals
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def test_v3_flat_signal_sizes_one_opening_and_arms_atr_stop():
    strategy, calls, _ = _harness(signals=(True, False, 5.0))
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._stop_price == _pytest.approx(90.0)


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], signals=(True, False, 5.0))
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_same_direction_cross_closes_reduce_only():
    strategy, calls, _ = _harness(long=True, signals=(True, False, 5.0))
    strategy._stop_price = 80.0
    strategy.on_bar(_hbar(low=95.0))
    assert calls == [("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, signals=(False, False, 5.0))
    strategy._stop_price = 90.0
    strategy.on_bar(_hbar(low=90.01))
    assert calls == []
    strategy.on_bar(_hbar(low=90.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_hbar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, signals=(False, True, 5.0))
    strategy._stop_price = 80.0
    strategy.on_bar(_hbar(low=99.0, high=101.0, close=100.0))
    assert calls == [("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._pending_reversal == (_OrderSide.SELL, 100.0, 110.0)
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.long, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL
    assert strategy._stop_price == _pytest.approx(110.0)


def test_v3_restart_without_stop_rebuilds_from_average_fill_and_atr():
    strategy, calls, _ = _harness(short=True, avg=100.0, atr=5.0)
    strategy.on_bar(_hbar(low=99.0, high=109.9))
    assert calls == [] and strategy._stop_price == _pytest.approx(110.0)
    strategy.on_bar(_hbar(low=99.0, high=110.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, avg=100.0, atr=None)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, record=False)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0, 110.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]
