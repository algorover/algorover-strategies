import importlib
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.fibonacci_extension_retracement_channel_breakout.strategy import (
    FibonacciChannelBreakout,
)
from strategies.fibonacci_extension_retracement_channel_breakout.strategy import (
    FibonacciChannelBreakoutConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class FibonacciChannelBreakoutTest(unittest.TestCase):
    def test_default_config_preserves_source_inputs(self) -> None:
        config = FibonacciChannelBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.order_fraction, 0.639393)
        self.assertFalse(config.reverse)
        self.assertEqual(config.warmup_days, 21)

    def test_breakouts_use_strict_previous_channel_boundaries(self) -> None:
        next_signal = FibonacciChannelBreakout._next_source_signal

        self.assertEqual(next_signal(101.0, 100.0, 90.0, 0), 1)
        self.assertEqual(next_signal(89.0, 100.0, 90.0, 1), -1)
        self.assertEqual(next_signal(100.0, 100.0, 90.0, -1), -1)
        self.assertEqual(next_signal(90.0, 100.0, 90.0, 1), 1)

    def test_signal_persists_inside_channel(self) -> None:
        next_signal = FibonacciChannelBreakout._next_source_signal

        self.assertEqual(next_signal(95.0, 100.0, 90.0, 1), 1)
        self.assertEqual(next_signal(95.0, 100.0, 90.0, -1), -1)

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        package = importlib.import_module(
            "strategies.fibonacci_extension_retracement_channel_breakout",
        )
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [FibonacciChannelBreakoutConfig])
        self.assertEqual(strategies, [FibonacciChannelBreakout])

    def test_json_files_preserve_daily_market_and_slug(self) -> None:
        default_config = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())

        self.assertEqual(
            default_config["strategy"]["bar_type"],
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(marketplace["slug"], "fibonacci-extension-retracement-channel-breakout")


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

from strategies.fibonacci_extension_retracement_channel_breakout import strategy as _module
from strategies.fibonacci_extension_retracement_channel_breakout.strategy import FibonacciChannelBreakout as _Strategy
from strategies.fibonacci_extension_retracement_channel_breakout.strategy import FibonacciChannelBreakoutConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fibonacci-extension-retracement-channel-breakout"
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
    for legacy in ("notional_fraction", "quantity", "order_quantity", "trade_size", "order_size_percent"):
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
    assert strategy["leverage"] * strategy["order_fraction"] == _pytest.approx(0.639393)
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


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None, volume=100.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: close if open_ is None else open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: volume),
        ts_event=0,
        ts_init=0,
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None,
             record=True, **config):
    calls = []
    positions = []
    if (long or short) and record:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(dict(stop_loss_pct=10.0, reverse=False))
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        clock=_NS(utc_now=lambda: None, timestamp_ns=lambda: 0),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
        elif isinstance(value, staticmethod):
            setattr(strategy, name, value.__func__)
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


def _channel():
    return _NS(initialized=True, upper=110.0, lower=90.0, update_raw=lambda high, low: None)


def _harness_attrs():
    return {"_exit_pending": False, "_pending_reversal": None,
            "source_signal": 0, "signal": 0, "channel": _channel()}


def test_v3_breakout_from_flat_sizes_one_opening():
    strategy, calls, _ = _harness()
    strategy.on_bar(_v3_bar(low=100.0, high=112.0, close=111.0))
    getattr(strategy, _SIZER).assert_called_once_with(111.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    strategy.on_bar(_v3_bar(low=100.0, high=112.0, close=111.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.source_signal = 1
    strategy.on_bar(_v3_bar(low=91.0, high=100.0, close=92.0))
    getattr(strategy, _SIZER).assert_not_called()
    strategy.channel.lower = 95.0
    strategy.on_bar(_v3_bar(low=93.0, high=100.0, close=94.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    assert strategy._pending_reversal == (_OrderSide.SELL, 94.0)
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(94.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL


def test_v3_stop_latches_then_source_direction_reenters_once_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.source_signal = 1
    strategy.on_bar(_v3_bar(low=90.01, high=100.0, close=95.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=90.0, high=100.0, close=95.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()  # no entry on the stop bar
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    assert strategy._exit_pending is True  # still pending orders
    strategy.on_bar(_v3_bar(low=95.0, high=100.0, close=96.0))
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    strategy.on_bar(_v3_bar(low=95.0, high=100.0, close=96.0))
    getattr(strategy, _SIZER).assert_called_once_with(96.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY


def test_v3_short_stop_uses_actual_average_entry():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.source_signal = -1
    strategy.on_bar(_v3_bar(low=95.0, high=109.99, close=100.0))
    assert calls == []
    strategy.on_bar(_v3_bar(low=95.0, high=110.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_without_position_record_closes_via_latch():
    strategy, calls, _ = _harness(long=True, record=False)
    strategy.on_bar(_v3_bar(low=100.0, high=105.0, close=101.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_shutdown_drops_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
