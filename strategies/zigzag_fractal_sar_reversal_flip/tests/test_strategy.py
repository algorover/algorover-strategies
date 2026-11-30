import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.zigzag_fractal_sar_reversal_flip import (
    ZigzagFractalSarReversalFlip,
    ZigzagFractalSarReversalFlipConfig,
)

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(
    close: float,
    *,
    index: int,
    high: float | None = None,
    low: float | None = None,
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    hi = high if high is not None else close + 2.0
    lo = low if low is not None else close - 2.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ZigzagFractalSarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ZigzagFractalSarReversalFlip(config)
        self.assertEqual(strategy.config.zigzag_depth, 5)

    def test_advance_warmup_path(self):
        config = ZigzagFractalSarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ZigzagFractalSarReversalFlip(config)
        price = 3000.0
        for index in range(1, 40):
            wobble = (index % 5) * 3.0
            strategy._advance(
                _make_bar(price + wobble, index=index, high=price + wobble + 5, low=price + wobble - 5),
                trade=False,
            )
        result = strategy._advance(
            _make_bar(price, index=40, high=price + 5, low=price - 5),
            trade=True,
        )
        self.assertIsNotNone(result)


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

from strategies.zigzag_fractal_sar_reversal_flip import strategy as _module
from strategies.zigzag_fractal_sar_reversal_flip.strategy import ZigzagFractalSarReversalFlip as _Strategy
from strategies.zigzag_fractal_sar_reversal_flip.strategy import ZigzagFractalSarReversalFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "zigzag-fractal-sar-reversal-flip"
_SIZER = "_qty"

_STOP_PARAMS = ("stop_loss_pct",)
_INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
]
_HARNESS_CFG = dict(stop_loss_pct=5.0)
_SIGNAL_METHOD = "_advance"
_LONG = (True, False, False, False)
_SHORT = (False, True, False, False)
_NONE = (False, False, False, False)
_QUIET_BAR = dict(low=104.5, high=105.0, close=105.0)


def _harness_state():
    return {}


def _arm(strategy, *, long, entry):
    """The added percent stop is derived from avg_px_open; nothing to arm."""


def _stop_level(*, long, entry):
    return entry * (0.95 if long else 1.05)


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
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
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
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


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


def test_v3_self_calls_resolve_to_defined_members():
    module_tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    tree = next(
        node for node in module_tree.body
        if isinstance(node, _ast.ClassDef) and node.name == _Strategy.__name__
    )
    used = {
        node.attr for node in _ast.walk(tree)
        if isinstance(node, _ast.Attribute)
        and isinstance(node.value, _ast.Name) and node.value.id == "self"
        and node.attr.startswith("_") and not node.attr.startswith("__")
    }
    defined = set(dir(_Strategy))
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Assign, _ast.AnnAssign)):
            targets = node.targets if isinstance(node, _ast.Assign) else [node.target]
            for target in targets:
                for item in _ast.walk(target):
                    if isinstance(item, _ast.Attribute) and isinstance(item.value, _ast.Name) \
                            and item.value.id == "self":
                        defined.add(item.attr)
    assert used <= defined, used - defined


# ------------------------------------------------------------ order-path harness


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None):
    return _NS(
        bar_type="signal",
        ts_event=1,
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
    cfg = dict(instrument_id="TEST", bar_type="signal")
    cfg.update(_HARNESS_CFG)
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(
            make_price=lambda value: value,
            multiplier=1.0,
            price_increment=_NS(as_double=lambda: 0.01, __float__=lambda: 0.01),
        ),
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
    base = {"_pending_entry": None, "_exit_pending": False}
    base.update(_harness_state())
    base[_SIGNAL_METHOD] = lambda *args, **kwargs: _NONE
    for name, value in {**base, **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _signal(value):
    return {_SIGNAL_METHOD: lambda *args, **kwargs: value}


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _closes(calls):
    return [call for call in calls if call[0] == "close"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_signal(_LONG))
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    getattr(strategy, _SIZER).assert_called_once_with(_QUIET_BAR["close"])
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert not getattr(submitted[0], "reduce_only", False)


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_signal(_LONG))
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=_QUIET_BAR["close"], attrs=_signal(_LONG))
    _arm(strategy, long=True, entry=_QUIET_BAR["close"])
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and _closes(calls) == []


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_signal(_LONG))
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []
    assert strategy._exit_pending is False  # flat with nothing pending releases the latch


def test_v3_stop_drops_staged_entry_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_entry = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_entry is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_long_loss_exit_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _arm(strategy, long=True, entry=100.0)
    stop = _stop_level(long=True, entry=100.0)
    strategy.on_bar(_v3_bar(low=stop + 0.01, high=100.5, close=100.0))
    assert _closes(calls) == []
    strategy.on_bar(_v3_bar(low=stop, high=100.5, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_without_stop_state_uses_average_fill():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    stop = _stop_level(long=True, entry=100.0)
    strategy.on_bar(_v3_bar(low=stop + 0.01, high=100.5, close=100.0))
    assert _closes(calls) == []
    strategy.on_bar(_v3_bar(low=stop, high=100.5, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_restart_position_without_average_fill_fails_closed():
    strategy, calls, _ = _harness(long=True, avg=0.0)
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    price = _QUIET_BAR["close"]
    strategy, calls, state = _harness(short=True, avg=price, attrs=_signal(_LONG))
    _arm(strategy, long=False, entry=price)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert _closes(calls) == [("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_entry == (_OrderSide.BUY, price)
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_called_once_with(price)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_entry is None


def test_v3_staged_reversal_is_dropped_on_next_bar():
    price = _QUIET_BAR["close"]
    strategy, calls, state = _harness(long=True, avg=price, attrs=_signal(_SHORT))
    _arm(strategy, long=True, entry=price)
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert strategy._pending_entry == (_OrderSide.SELL, price)
    setattr(strategy, _SIGNAL_METHOD, lambda *args, **kwargs: _NONE)
    state.orders = [object()]
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert strategy._pending_entry is None
    _flatten(state)
    state.orders = []
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_loss_exit_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _arm(strategy, long=False, entry=100.0)
    stop = _stop_level(long=False, entry=100.0)
    strategy.on_bar(_v3_bar(low=99.9, high=stop - 0.01, close=100.0))
    assert _closes(calls) == []
    strategy.on_bar(_v3_bar(low=99.9, high=stop, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_reversal_opens_when_close_fills_synchronously():
    price = _QUIET_BAR["close"]
    strategy, calls, state = _harness(short=True, avg=price, attrs=_signal(_LONG))
    _arm(strategy, long=False, entry=price)

    def close_now(ident, reduce_only):
        calls.append(("close", ident, reduce_only))
        _flatten(state)
        strategy.on_position_closed(object())

    strategy.close_all_positions = close_now
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    getattr(strategy, _SIZER).assert_called_once_with(price)
    assert _closes(calls) == [("close", "TEST", True)]
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY


def test_v3_sar_exit_then_opposite_entry_is_staged_behind_the_close():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_signal((False, True, True, False)))
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert _closes(calls) == [("close", "TEST", True)]  # one close, not a second one for the flip
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._pending_entry == (_OrderSide.SELL, 105.0)
    _flatten(state)
    strategy.on_position_closed(object())
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL


def test_v3_sar_exit_without_entry_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=105.0, attrs=_signal((False, False, False, True)))
    strategy.on_bar(_v3_bar(**_QUIET_BAR))
    assert _closes(calls) == [("close", "TEST", True)]
    assert strategy._pending_entry is None and strategy._exit_pending is False
