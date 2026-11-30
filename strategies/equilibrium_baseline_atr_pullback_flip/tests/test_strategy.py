import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.equilibrium_baseline_atr_pullback_flip import (
    EquilibriumBaselineAtrPullbackFlip,
    EquilibriumBaselineAtrPullbackFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EquilibriumBaselineAtrPullbackFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            equilibrium_length=5,
            candles_for_trend=3,
            atr_average_length=20,
        )
        self.strategy = EquilibriumBaselineAtrPullbackFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.use_reverse)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(30):
            close += 200.0 if index % 2 == 0 else -150.0
            self.strategy._advance(_bar(self.bar_type, close, index + 1), trade=True)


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

from strategies.equilibrium_baseline_atr_pullback_flip import strategy as _module
from strategies.equilibrium_baseline_atr_pullback_flip.strategy import EquilibriumBaselineAtrPullbackFlip as _Strategy
from strategies.equilibrium_baseline_atr_pullback_flip.strategy import EquilibriumBaselineAtrPullbackFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "equilibrium-baseline-atr-pullback-flip"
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
        {"use_tp_sl": False},
        {"stop_multiplier": 0.05},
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


def _state(*, fill_long=False, fill_short=False, ref=100.0, atr=5.0, big=False):
    return {"fill_long": fill_long, "fill_short": fill_short, "entry_ref": ref,
            "atr_averaged": atr, "big_candle_exit": big}


def _harness(*, long=False, short=False, avg=100.0, record=True, open_orders=(), state=None):
    calls = []
    positions = []
    if (long or short) and record:
        positions.append(_NS(avg_px_open=avg))
    book = _NS(long=long, short=short, positions=positions, orders=list(open_orders),
               state=state if state is not None else _state())
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=object(),
        portfolio=_NS(
            is_net_long=lambda ident: book.long,
            is_net_short=lambda ident: book.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(book.orders),
            positions_open=lambda **kw: list(book.positions),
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
    strategy._exit_pending = False
    strategy._pending_reversal = None
    strategy._stop_price = 0.0
    strategy._take_profit_price = 0.0
    strategy._entry_ref = 0.0
    strategy._advance = lambda bar, trade: book.state
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, book


def test_v3_flat_fill_sizes_one_opening_and_arms_atr_bracket():
    strategy, calls, _ = _harness(state=_state(fill_short=True, ref=102.0, atr=5.0))
    strategy.on_bar(_hbar(close=100.0))
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL
    assert strategy._stop_price == _pytest.approx(112.0)
    assert strategy._take_profit_price == _pytest.approx(92.0)


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], state=_state(fill_long=True))
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, book = _harness(long=True, state=_state(fill_long=True))
    strategy._stop_price, strategy._take_profit_price = 90.0, 120.0
    strategy.on_bar(_hbar(low=90.01, high=119.99))
    assert calls == []
    strategy.on_bar(_hbar(low=90.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_hbar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    book.long, book.positions, book.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST")]
    book.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_big_candle_exit_closes_reduce_only_without_entry():
    strategy, calls, _ = _harness(short=True, state=_state(fill_long=True, big=True))
    strategy._stop_price, strategy._take_profit_price = 130.0, 80.0
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, book = _harness(long=True, state=_state(fill_short=True, ref=100.0, atr=5.0))
    strategy._stop_price, strategy._take_profit_price = 80.0, 130.0
    strategy.on_bar(_hbar(low=99.0, high=101.0, close=100.0))
    assert calls == [("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    book.long, book.positions, book.orders = False, [], [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    book.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(100.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL
    assert strategy._stop_price == _pytest.approx(110.0)
    assert strategy._pending_reversal is None


def test_v3_restart_without_brackets_rebuilds_from_average_fill():
    strategy, calls, _ = _harness(long=True, avg=100.0, state=_state(atr=5.0))
    strategy.on_bar(_hbar(low=90.5, high=109.0))
    assert calls == []
    assert strategy._stop_price == _pytest.approx(90.0)
    assert strategy._take_profit_price == _pytest.approx(110.0)
    strategy.on_bar(_hbar(low=89.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, state=_state(atr=0.0))
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(short=True, record=False)
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0, 110.0, 90.0, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]
