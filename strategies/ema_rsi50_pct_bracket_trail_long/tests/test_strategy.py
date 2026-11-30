import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi50_pct_bracket_trail_long import (
    EmaRsi50PctBracketTrailLong,
    EmaRsi50PctBracketTrailLongConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaRsi50PctBracketTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaRsi50PctBracketTrailLong(config)
        self.assertEqual(strategy.config.fast_ema_length, 27)
        self.assertEqual(strategy.config.slow_ema_length, 63)
        self.assertAlmostEqual(strategy.config.trail_pct, 0.03)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = EmaRsi50PctBracketTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
        )
        strategy = EmaRsi50PctBracketTrailLong(config)
        close = 100.0
        for index in range(70):
            close += 0.8 if index % 3 else -0.3
            long_sig, signal_exit = strategy._advance(
                _bar(bar_type, close - 0.2, close + 0.5, close - 0.6, close, index + 1),
                trade=True,
            )
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(signal_exit, bool)


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _OrderSide

from strategies.ema_rsi50_pct_bracket_trail_long import strategy as _module
from strategies.ema_rsi50_pct_bracket_trail_long.strategy import EmaRsi50PctBracketTrailLong as _Strategy
from strategies.ema_rsi50_pct_bracket_trail_long.strategy import EmaRsi50PctBracketTrailLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ema-rsi50-pct-bracket-trail-long"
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
    return {"_advance": lambda bar, trade: (False, False), "_exit_pending": False,
            "_stop_price": 0.0, "_take_profit_price": 0.0, "_high_water": 0.0,
            "_trail_stop_price": 0.0}


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _signals(long=False, exit_=False):
    return {"_advance": lambda bar, trade: (long and trade, exit_ and trade)}


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 0.0005},
        {"stop_loss_pct": 1.0},
        {"trail_pct": 1.0},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def _armed(strategy, entry=100.0):
    strategy._arm_brackets(entry)


def test_v3_average_fill_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, trail_pct=0.5, attrs=_signals(long=True))
    # Close-refreshed stop and trail far below; only the fixed average-fill stop can fire.
    strategy._stop_price, strategy._take_profit_price = 1.0, 1000.0
    strategy._high_water, strategy._trail_stop_price = 1.0, 0.5
    strategy.on_bar(_hbar(low=95.0, high=100.0, close=96.0))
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


def test_v3_average_fill_stop_near_miss_does_not_close():
    strategy, calls, _ = _harness(long=True, avg=100.0, trail_pct=0.5, attrs=_signals())
    strategy._stop_price, strategy._take_profit_price = 1.0, 1000.0
    strategy._high_water, strategy._trail_stop_price = 1.0, 0.5
    strategy.on_bar(_hbar(low=95.01, high=100.0, close=99.0))
    assert calls == []


def test_v3_trail_hit_latches():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_signals())
    _armed(strategy)
    strategy.on_bar(_hbar(low=96.9, high=100.0, close=99.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_without_brackets_rearms_from_average_fill():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_signals())
    strategy.on_bar(_hbar(low=98.0, high=101.0, close=99.0))
    assert calls == []
    assert strategy._trail_stop_price == _pytest.approx(101.0 * 0.97)
    assert strategy._take_profit_price == _pytest.approx(99.0 * 1.10)
    strategy, calls, _ = _harness(long=True, avg=0.0, attrs=_signals())
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_signals(long=True))
    strategy._exit_pending = True
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_flat_signal_sizes_one_long_opening_and_arms_brackets():
    strategy, calls, _ = _harness(attrs=_signals(long=True))
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._stop_price == _pytest.approx(95.0)
    assert strategy._trail_stop_price == _pytest.approx(97.0)


def test_v3_rejected_sizing_leaves_brackets_unarmed():
    strategy, calls, _ = _harness(attrs=_signals(long=True))
    setattr(strategy, _SIZER, _Mock(return_value=None))
    strategy.on_bar(_hbar(close=100.0))
    assert _submitted(calls) == [] and strategy._stop_price == 0.0


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_signals(long=True))
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_signal_exit_closes_reduce_only_without_entry():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_signals(exit_=True))
    _armed(strategy)
    strategy.on_bar(_hbar(low=99.0, high=101.0, close=100.0))
    assert calls == [("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_unexpected_short_is_closed_through_latch():
    strategy, calls, _ = _harness(short=True, attrs=_signals(long=True))
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
