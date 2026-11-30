from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ichimoku_span_b_trend_strategy import __all__
from strategies.ichimoku_span_b_trend_strategy.strategy import (
    IchimokuSpanBTrendStrategy,
    IchimokuSpanBTrendStrategyConfig,
    span_b_signal,
)


class SpanBSignalTests(unittest.TestCase):
    def test_signal_matches_source_direction_without_cross_requirement(self) -> None:
        highs = [12.0, 11.0, 10.0]
        lows = [8.0, 9.0, 9.0]
        self.assertEqual(
            span_b_signal(
                highs=highs,
                lows=lows,
                closes=[9.0, 9.5, 10.5],
                span_b_period=3,
            ),
            "LONG",
        )
        self.assertEqual(
            span_b_signal(
                highs=highs,
                lows=lows,
                closes=[11.0, 10.5, 9.5],
                span_b_period=3,
            ),
            "SHORT",
        )

    def test_signal_is_neutral_at_span_b_and_before_warmup(self) -> None:
        self.assertIsNone(
            span_b_signal(
                highs=[12.0, 11.0, 10.0],
                lows=[8.0, 9.0, 9.0],
                closes=[10.0, 10.0, 10.0],
                span_b_period=3,
            )
        )
        self.assertIsNone(
            span_b_signal(
                highs=[12.0, 11.0],
                lows=[8.0, 9.0],
                closes=[10.0, 10.0],
                span_b_period=3,
            )
        )

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = IchimokuSpanBTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            conversion_period=9,
            base_period=26,
            span_b_period=52,
            displacement=26,
        )
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.span_b_period, 52)
        self.assertEqual(config.displacement, 26)


class PackageContractTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = IchimokuSpanBTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            conversion_period=strategy["conversion_period"],
            base_period=strategy["base_period"],
            span_b_period=strategy["span_b_period"],
            displacement=strategy["displacement"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.span_b_period)

    def test_discovery_resolves_the_strategy(self) -> None:
        resolved = resolve_strategy(
            "ichimoku_span_b_trend_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, IchimokuSpanBTrendStrategy)
        self.assertIs(resolved.config_cls, IchimokuSpanBTrendStrategyConfig)

    def test_marketplace_version_is_semver(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text())
        self.assertRegex(metadata["version"], r"^\d+\.\d+\.\d+$")

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            IchimokuSpanBTrendStrategy,
            IchimokuSpanBTrendStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "IchimokuSpanBTrendStrategy",
                "IchimokuSpanBTrendStrategyConfig",
            ],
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

from strategies.ichimoku_span_b_trend_strategy import strategy as _module
from strategies.ichimoku_span_b_trend_strategy.strategy import IchimokuSpanBTrendStrategy as _Strategy
from strategies.ichimoku_span_b_trend_strategy.strategy import IchimokuSpanBTrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ichimoku-span-b-trend-strategy"
_SIZER = "_qty"
_MONDAY_NS = 1_754_870_400_000_000_000
_STOP_PCT = 5.0
_SHORTS = True
_PCT_STOP = True
_REVERSAL = True
_INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.01},
]
_CFG_EXTRA = dict(stop_loss_pct=5.0, span_b_period=26)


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
    if "stop_loss_pct" in strategy:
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


@_pytest.mark.parametrize("overrides", _INVALID)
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


def test_v3_preset_sizing_scales_with_equity_and_obeys_cap():
    preset = _v3_preset()["strategy"]
    strategy = _sizing_strategy(**{key: preset[key] for key in (
        "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
        "max_total_exposure_fraction")})
    assert _size(strategy) is not None
    equity = preset["initial_capital"] * preset["leverage"] * preset["order_fraction"] / (
        2 * preset["max_equivalent_leverage"])
    quantity = _size(strategy, equity=equity)
    expected = equity * preset["leverage"] * preset["order_fraction"] / 200.0
    assert float(quantity) == _pytest.approx(expected, abs=0.01)
    assert _size(strategy, equity=equity, gross=equity * preset["max_equivalent_leverage"]) is None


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


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None, ts=_MONDAY_NS):
    return _NS(
        bar_type="signal",
        ts_event=ts,
        open=_NS(as_double=lambda: close if open_ is None else open_),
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
    cfg.update(_CFG_EXTRA)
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
        order_factory=_NS(market=lambda *a, **kw: _NS(kind="market", **kw)),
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



def _harness_attrs():
    return {"_pending_reversal": None, "_exit_pending": False, "_bars": [], "_last_price": None,
            "_signal": None}


def _long_signal():
    return {"_signal": "LONG"}


def _short_signal():
    return {"_signal": "SHORT"}


_SIGNAL_BAR = dict(low=104.5, high=105.0, close=105.0)
_SHORT_BAR = _SIGNAL_BAR


def _on_bar(strategy, bar):
    with _patch.object(_module, "span_b_signal", lambda **kw: strategy._signal):
        strategy.on_bar(bar)


def _long_stop_bar(offset=0.0):
    edge = 100.0 - _STOP_PCT + offset
    return _v3_bar(low=edge, high=100.0, close=edge)


def _short_stop_bar(offset=0.0):
    edge = 100.0 + _STOP_PCT - offset
    return _v3_bar(low=100.0, high=edge, close=edge)


@_pytest.mark.skipif(not _PCT_STOP, reason="no percent stop")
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


@_pytest.mark.skipif(not _PCT_STOP, reason="no percent stop")
def test_v3_long_stop_near_miss_keeps_position():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _on_bar(strategy, _long_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    assert strategy._exit_pending is False


@_pytest.mark.skipif(not (_SHORTS and _PCT_STOP), reason="long-only source or no percent stop")
def test_v3_short_stop_closes_reduce_only_and_near_miss_does_not():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _on_bar(strategy, _short_stop_bar(0.01))
    assert ("close", "TEST", True) not in calls
    _on_bar(strategy, _short_stop_bar())
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


@_pytest.mark.skipif(not _PCT_STOP, reason="no percent stop")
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
    assert _submitted(calls) == []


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


@_pytest.mark.skipif(not _REVERSAL, reason="source never reverses in one step")
def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=_SIGNAL_BAR["close"], attrs=_long_signal())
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


@_pytest.mark.skipif(not _REVERSAL, reason="source never reverses in one step")
def test_v3_short_reversal_from_long_closes_first():
    strategy, calls, state = _harness(long=True, avg=_SHORT_BAR["close"], attrs=_short_signal())
    _on_bar(strategy, _v3_bar(**_SHORT_BAR))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._pending_reversal == (_OrderSide.SELL, _SHORT_BAR["close"])


@_pytest.mark.skipif(not _REVERSAL, reason="source never reverses in one step")
def test_v3_stop_drops_pending_reversal():
    strategy, calls, state = _harness(short=True, avg=_SIGNAL_BAR["close"], attrs=_long_signal())
    _on_bar(strategy, _v3_bar(**_SIGNAL_BAR))
    assert strategy._pending_reversal is not None
    strategy.on_stop()
    assert strategy._pending_reversal is None
