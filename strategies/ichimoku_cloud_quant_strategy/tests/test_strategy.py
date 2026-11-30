from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.ichimoku_cloud_quant_strategy import __all__
from strategies.ichimoku_cloud_quant_strategy.strategy import (
    IchimokuCloudQuantStrategy,
    IchimokuCloudQuantStrategyConfig,
    SignalState,
    _option_matches,
    _risk_exit,
    evaluate_signal,
)


class IchimokuCloudQuantStrategyTests(unittest.TestCase):
    def _signal(self, **overrides) -> SignalState:
        # The final two windows force a fresh bullish Tenkan/Kijun cross.
        values = {
            "highs": [20.0] * 78,
            "lows": [10.0] * 78,
            "closes": [15.0] * 78,
            "trading_mode": "Long",
            "entry_signal_long": "Bullish All",
            "exit_signal_long": "Bearish Weak",
            "entry_signal_short": "None",
            "exit_signal_short": "None",
            "tenkan_periods": 2,
            "kijun_periods": 3,
            "chikou_periods": 4,
            "displacement": 2,
        }
        values["highs"][-3:] = [20.0, 20.0, 30.0]
        values["lows"][-3:] = [0.0, 10.0, 20.0]
        values.update(overrides)
        return evaluate_signal(**values)

    def test_default_entry_accepts_any_classified_bullish_cross(self) -> None:
        self.assertTrue(self._signal().enter_long)

    def test_cross_requires_previous_tenkan_at_or_below_kijun(self) -> None:
        highs = [20.0] * 78
        lows = [10.0] * 78
        highs[-4:] = [20.0, 30.0, 30.0, 30.0]
        lows[-4:] = [10.0, 20.0, 20.0, 20.0]
        self.assertFalse(self._signal(highs=highs, lows=lows).enter_long)

    def test_default_long_exit_only_accepts_weak_bearish_signal(self) -> None:
        self.assertTrue(_option_matches("Bearish Weak", "Weak", "Bearish"))
        self.assertFalse(_option_matches("Bearish Weak", "Strong", "Bearish"))

        highs = [20.0] * 78
        lows = [10.0] * 78
        highs[-3:] = [40.0, 30.0, 20.0]
        lows[-3:] = [20.0, 20.0, 10.0]
        signal = self._signal(
            highs=highs,
            lows=lows,
            displacement=10,
        )
        self.assertTrue(signal.exit_long)

    def test_signal_waits_for_displaced_span_b_and_previous_cross_bar(self) -> None:
        self.assertEqual(
            self._signal(highs=[20.0] * 4, lows=[10.0] * 4, closes=[15.0] * 4),
            SignalState(),
        )

    def test_short_direction_is_only_enabled_by_short_mode(self) -> None:
        self.assertFalse(self._signal(entry_signal_short="Bearish All").enter_short)

    def test_percentage_exits_are_disabled_at_zero_and_symmetric(self) -> None:
        self.assertFalse(
            _risk_exit(
                side="Long",
                close=80.0,
                entry=100.0,
                take_profit_pct=0.0,
                stop_loss_pct=0.0,
            ),
        )
        self.assertTrue(
            _risk_exit(
                side="Long",
                close=110.0,
                entry=100.0,
                take_profit_pct=10.0,
                stop_loss_pct=5.0,
            ),
        )
        self.assertTrue(
            _risk_exit(
                side="Short",
                close=90.0,
                entry=100.0,
                take_profit_pct=10.0,
                stop_loss_pct=5.0,
            ),
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [IchimokuCloudQuantStrategy, IchimokuCloudQuantStrategyConfig]
        self.assertEqual(
            __all__,
            ["IchimokuCloudQuantStrategy", "IchimokuCloudQuantStrategyConfig"],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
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

from strategies.ichimoku_cloud_quant_strategy import strategy as _module
from strategies.ichimoku_cloud_quant_strategy.strategy import IchimokuCloudQuantStrategy as _Strategy
from strategies.ichimoku_cloud_quant_strategy.strategy import IchimokuCloudQuantStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ichimoku-cloud-quant-strategy"
_SIZER = "_qty"
_STOP_PCT = 10.0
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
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
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.01},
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
        volume=_NS(as_double=lambda: 100.0),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(dict(stop_loss_pct=_STOP_PCT, allow_long=True, allow_short=True))
    cfg.update(_harness_cfg())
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
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


from strategies.ichimoku_cloud_quant_strategy.strategy import SignalState as _SignalState

_REVERSAL = False
_SIG = {"value": _SignalState()}


@_pytest.fixture(autouse=True)
def _stub_signal():
    _SIG["value"] = _SignalState()
    with _patch.object(_module, "evaluate_signal", lambda **kw: _SIG["value"]):
        yield


def _harness_cfg():
    return {
        "trading_mode": "Long",
        "entry_signal_long": "Bullish All",
        "exit_signal_long": "Bearish Weak",
        "entry_signal_short": "None",
        "exit_signal_short": "None",
        "take_profit_pct": 0.0,
        "tenkan_periods": 9,
        "kijun_periods": 26,
        "chikou_periods": 52,
        "displacement": 26,
    }


def _harness_attrs():
    return {"_exit_pending": False, "_bars": []}


def _long_signal():
    _SIG["value"] = _SignalState(enter_long=True)
    return {}


def _short_signal():
    _SIG["value"] = _SignalState(exit_long=True)
    return {}


_SIGNAL_BAR = dict(low=104.5, high=105.0, close=105.0)


def test_v3_bearish_exit_signal_closes_long_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs=_short_signal())
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_mode_opens_short_and_stop_is_required():
    strategy, calls, _ = _harness()
    strategy.config.trading_mode = "Short"
    _SIG["value"] = _SignalState(enter_short=True)
    strategy.on_bar(_v3_bar(**_SIGNAL_BAR))
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(trading_mode="Sideways"))
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(take_profit_pct=-1.0))


def _on_bar(strategy, bar):
    strategy.on_bar(bar)


def _long_stop_bar(offset=0.0):
    edge = 100.0 - _STOP_PCT + offset
    return _v3_bar(low=edge, high=100.0, close=edge)


def _short_stop_bar(offset=0.0):
    edge = 100.0 + _STOP_PCT - offset
    return _v3_bar(low=100.0, high=edge, close=edge)


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar())
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    _on_bar(strategy, _v3_bar(low=100.0, high=100.0, close=100.0))  # still open: keep closing
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    state.orders = [object()]
    calls.clear()
    _on_bar(strategy, _v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_long_stop_near_miss_keeps_position():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    assert strategy._exit_pending is False


@_pytest.mark.skipif(not _SHORTS, reason="long-only source")
def test_v3_short_stop_closes_reduce_only_and_near_miss_does_not():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _on_bar(strategy, _short_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    _on_bar(strategy, _short_stop_bar())
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_without_strategy_state_is_still_protected():
    # A fresh instance (restart) holding a position has no entry/bracket state;
    # the loss exit must still be derived from the actual average fill.
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar())
    assert ("close", "TEST", True) in calls
    assert strategy._exit_pending is True


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_called_once_with(_SIGNAL_BAR["close"])
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert ("close", "TEST", True) not in calls


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=_SIGNAL_BAR["close"], attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_long_signal())
    strategy._exit_pending = True
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (_OrderSide.BUY, _SIGNAL_BAR["close"])
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(_SIGNAL_BAR["close"])
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_short_reversal_from_long_closes_first():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_short_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._pending_reversal == (_OrderSide.SELL, _SIGNAL_BAR["close"])


@_pytest.mark.skipif(not globals().get("_REVERSAL", _SHORTS), reason="no reversal topology")
def test_v3_stale_reversal_is_dropped_next_bar_and_stop_drops_it():
    strategy, calls, state = _harness(short=True, avg=105.0, attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert strategy._pending_reversal is not None
    strategy.on_stop()
    assert strategy._pending_reversal is None
