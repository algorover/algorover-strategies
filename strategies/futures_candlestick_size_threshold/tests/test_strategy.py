from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.futures_candlestick_size_threshold import __all__
from strategies.futures_candlestick_size_threshold.strategy import CandlestickSizeThresholdSignal
from strategies.futures_candlestick_size_threshold.strategy import FuturesCandlestickSizeThresholdConfig
from strategies.futures_candlestick_size_threshold.strategy import close_anchored_exit_reason


class CandlestickSizeThresholdSignalTest(unittest.TestCase):
    def test_source_defaults_and_signal_directions(self) -> None:
        signal = CandlestickSizeThresholdSignal()
        valid_time = datetime(2026, 5, 20, 13, tzinfo=timezone.utc)
        self.assertEqual(signal.update(valid_time, 100.0, 100.3, 100.0, 100.2, 0.01), "LONG")

        signal = CandlestickSizeThresholdSignal()
        self.assertEqual(signal.update(valid_time, 100.2, 100.3, 100.0, 100.1, 0.01), "SHORT")

    def test_threshold_time_window_and_daily_limit(self) -> None:
        signal = CandlestickSizeThresholdSignal()
        before_window = datetime(2026, 5, 20, 12, 59, tzinfo=timezone.utc)
        in_window = datetime(2026, 5, 20, 13, tzinfo=timezone.utc)
        next_day = in_window + timedelta(days=1)
        self.assertIsNone(signal.update(before_window, 100.0, 101.0, 99.0, 100.5, 0.01))
        self.assertIsNone(signal.update(in_window, 100.0, 100.24, 100.0, 100.2, 0.01))
        self.assertEqual(signal.update(in_window, 100.0, 100.25, 100.0, 100.2, 0.01), "LONG")
        self.assertIsNone(signal.update(in_window, 100.2, 100.5, 100.0, 100.1, 0.01))
        self.assertEqual(signal.update(next_day, 100.2, 100.5, 100.0, 100.1, 0.01), "SHORT")

    def test_doji_consumes_the_source_daily_attempt(self) -> None:
        signal = CandlestickSizeThresholdSignal()
        valid_time = datetime(2026, 5, 20, 13, tzinfo=timezone.utc)
        self.assertIsNone(signal.update(valid_time, 100.0, 100.3, 99.9, 100.0, 0.01))
        self.assertIsNone(signal.update(valid_time, 100.0, 100.3, 99.9, 100.2, 0.01))


class CloseAnchoredExitTest(unittest.TestCase):
    def test_long_and_short_exit_levels_follow_previous_close(self) -> None:
        self.assertEqual(
            close_anchored_exit_reason("LONG", 100.0, 100.6, 99.9, 100.0, 0.4, 0.5),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            close_anchored_exit_reason("SHORT", 100.0, 100.1, 99.4, 100.0, 0.4, 0.5),
            "TAKE_PROFIT",
        )

    def test_intrabar_path_resolves_a_bar_touching_both_levels(self) -> None:
        self.assertEqual(
            close_anchored_exit_reason("LONG", 100.4, 100.6, 99.5, 100.0, 0.4, 0.5),
            "TAKE_PROFIT",
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.futures_candlestick_size_threshold as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = FuturesCandlestickSizeThresholdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.candle_size_threshold_ticks, 25.0)
        self.assertEqual(config.take_profit_ticks, 50.0)
        self.assertEqual(config.stop_loss_ticks, 40.0)
        self.assertEqual((config.start_hour, config.start_minute), (7, 0))
        self.assertEqual((config.end_hour, config.end_minute), (9, 15))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy_config = FuturesCandlestickSizeThresholdConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "futures_candlestick_size_threshold", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertEqual(resolved.strategy_cls.__name__, "FuturesCandlestickSizeThresholdStrategy")
        self.assertEqual(resolved.config_cls.__name__, "FuturesCandlestickSizeThresholdConfig")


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

from strategies.futures_candlestick_size_threshold import strategy as _module
from strategies.futures_candlestick_size_threshold.strategy import FuturesCandlestickSizeThresholdStrategy as _Strategy
from strategies.futures_candlestick_size_threshold.strategy import FuturesCandlestickSizeThresholdConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "futures-candlestick-size-threshold"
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
    for name in ('stop_loss_pct', 'stop_loss_ticks'):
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
        {"stop_loss_ticks": 0.001},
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
        "_exit_reference_close": None,
        "signal": _NS(update=lambda *a, **k: None),
        "instrument": _NS(make_price=lambda value: value, multiplier=1.0,
                          price_increment=_NS(as_double=lambda: 0.01)),
    }


def _direction(value):
    return {"signal": _NS(update=lambda *a, **k: value)}


def _bar(*, low=100.0, high=110.0, close=105.0, open_=None):
    bar = _v3_bar(low=low, high=high, close=close, open_=open_ if open_ is not None else low)
    bar.ts_event = 1_780_000_000_000_000_000
    return bar


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_direction("SHORT"))
    strategy.on_bar(_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL
    assert strategy._exit_reference_close == 105.0


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_direction("LONG"))
    strategy.on_bar(_bar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs=_direction("LONG"))
    strategy.on_bar(_bar(low=104.9, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_direction("SHORT"))
    strategy.on_bar(_bar(low=104.9, high=105.0, close=105.0))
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


def test_v3_percent_stop_from_average_fill_latches_until_flat():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, state = _harness(short=True, avg=100.0)
    strategy.on_bar(_bar(low=99.99, high=100.0 + pct - 0.01, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_bar(low=99.99, high=100.0 + pct, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.signal = _NS(update=lambda *a, **k: "LONG")
    strategy.on_bar(_bar(low=99.99, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_position_uses_average_fill_stop_or_fails_closed():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, _ = _harness(long=True, avg=100.0)  # no reference close after restart
    strategy.on_bar(_bar(low=100.0 - pct, high=100.0, close=99.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, avg=0.0)
    strategy.on_bar(_bar(low=100.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_close_anchored_bracket_still_exits_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={"_exit_reference_close": 100.0})
    strategy.on_bar(_bar(low=99.5, high=100.1, close=99.8, open_=100.0))  # 40-tick stop at 99.6
    assert ("close", "TEST", True) in calls and strategy._exit_reference_close is None


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
