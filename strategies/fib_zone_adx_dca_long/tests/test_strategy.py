import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_zone_adx_dca_long import FibZoneAdxDcaLong, FibZoneAdxDcaLongConfig


def _bar(close: float, ts: int, *, high: float | None = None, low: float | None = None) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    hi = high if high is not None else close + 500.0
    lo = low if low is not None else close - 500.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 100:.1f}"),
        high=Price.from_str(f"{hi:.1f}"),
        low=Price.from_str(f"{lo:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FibZoneAdxDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        FibZoneAdxDcaLong(config)

    def test_indicator_path_warms(self):
        config = FibZoneAdxDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fib_length=5,
            di_length=5,
            adx_smoothing=5,
        )
        strategy = FibZoneAdxDcaLong(config)
        last = None
        for i in range(40):
            close = 90000.0 + math.sin(i / 4.0) * 8000.0
            last = strategy._advance(_bar(close, i + 1), trade=True)
        self.assertIsNotNone(last)
        self.assertIn("entry", last)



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

from strategies.fib_zone_adx_dca_long import strategy as _module
from strategies.fib_zone_adx_dca_long.strategy import FibZoneAdxDcaLong as _Strategy
from strategies.fib_zone_adx_dca_long.strategy import FibZoneAdxDcaLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "fib-zone-adx-dca-long"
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
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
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


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price, **kwargs)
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
        ts_event=10,
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(_v3_preset()["strategy"])
    cfg.update(instrument_id="TEST", bar_type="signal")
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0,
                       make_qty=lambda raw, round_down=True: raw),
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


def _harness_attrs():
    return {
        "_exit_pending": False,
        "_cycle_active": False,
        "_initial_price": 0.0,
        "_current_so": 0,
        "_safety_legs": 0,
        "_avg_price": 0.0,
        "_position_qty": lambda: 1.0,
        "_advance": lambda *a, **k: {"entry": False},
    }


def _entry():
    return {"_advance": lambda *a, **k: {"entry": True}}


def _active(strategy, *, so=1, legs=0, initial=100.0, avg=100.0):
    strategy._cycle_active = True
    strategy._current_so = so
    strategy._safety_legs = legs
    strategy._initial_price = initial
    strategy._avg_price = avg


def _preset_sizing_strategy():
    preset = _v3_preset()["strategy"]
    keys = ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
            "max_total_exposure_fraction")
    return _sizing_strategy(**{key: preset[key] for key in keys})


def test_v3_preset_full_cycle_fits_envelope_and_maps_legacy_usd():
    strategy = _v3_preset()["strategy"]
    base = strategy["initial_capital"] * strategy["leverage"] * strategy["order_fraction"]
    assert base == _pytest.approx(100.0)  # legacy base_order_usd
    assert base * strategy["safety_order_multiplier"] == _pytest.approx(200.0)  # safety_order_usd
    full = _module.cycle_fraction(
        order_fraction=strategy["order_fraction"],
        safety_order_multiplier=strategy["safety_order_multiplier"],
        volume_scale=strategy["safety_volume_scale"],
        max_safety_orders=strategy["max_safety_orders"],
    )
    assert full == _pytest.approx(0.063)
    assert full <= strategy["max_total_exposure_fraction"] <= 1


def test_v3_last_safety_leg_succeeds_and_next_leg_is_rejected(capsys):
    strategy = _preset_sizing_strategy()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction
    cfg = _v3_preset()["strategy"]
    base = cfg["initial_capital"] * cfg["order_fraction"]
    legs = [
        _module.safety_leg_multiplier(
            safety_order_multiplier=cfg["safety_order_multiplier"],
            volume_scale=cfg["safety_volume_scale"],
            current_so=so,
        )
        for so in range(1, cfg["max_safety_orders"] + 2)
    ]
    filled = base * (1.0 + sum(legs[:-2]))  # base plus the first four safety legs
    last = _size(strategy, gross=filled, price=100.0, multiplier=legs[-2])
    assert float(last) == _pytest.approx(base * legs[-2] / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    filled += base * legs[-2]
    assert _size(strategy, gross=filled, price=100.0, multiplier=legs[-1]) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.001, "max_total_exposure_fraction": 1.5},
        {"max_safety_orders": 6},
        {"safety_volume_scale": 3.0},
        {"leverage": 0.5},
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.05},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_flat_entry_sizes_one_base_leg():
    strategy, calls, _ = _harness(attrs=_entry())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0, 1.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy._cycle_active and strategy._current_so == 1


def test_v3_pending_order_blocks_opening_and_safety_leg():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_entry())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    held, calls2, _ = _harness(long=True, open_orders=[object()])
    _active(held)
    held.on_bar(_v3_bar(low=90.0, high=100.0, close=95.0))
    for s in (strategy, held):
        getattr(s, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and _submitted(calls2) == []


def test_v3_safety_leg_sized_at_threshold_with_bounded_multiplier():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _active(strategy, so=2, legs=1)
    strategy.on_bar(_v3_bar(low=85.0, high=90.0, close=88.0))  # so=2 threshold 85.6
    getattr(strategy, _SIZER).assert_called_once_with(_pytest.approx(85.6), 4.0)
    assert len(_submitted(calls)) == 1
    assert strategy._current_so == 3 and strategy._safety_legs == 2


def test_v3_source_bound_stops_safety_legs_after_last_leg():
    strategy, calls, _ = _harness(long=True, avg=60.0)
    _active(strategy, so=6, legs=5, avg=60.0)
    strategy.on_bar(_v3_bar(low=34.0, high=40.0, close=35.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_take_profit_closes_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _active(strategy)
    strategy.on_bar(_v3_bar(low=110.0, high=122.0, close=120.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()
    assert strategy._cycle_active is False


def test_v3_percent_stop_from_average_fill_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=45.01, high=50.0, close=46.0))
    assert ("close", "TEST", True) not in calls
    _active(strategy, so=6, legs=5)
    strategy.on_bar(_v3_bar(low=45.0, high=50.0, close=46.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy._cycle_active is False
    calls.clear()
    strategy._advance = _entry()["_advance"]
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_position_uses_average_fill_stop_or_fails_closed():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={"_advance": lambda *a, **k: None})
    strategy.on_bar(_v3_bar(low=44.0, high=50.0, close=46.0))  # indicators still warming up
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    missing, calls2, _ = _harness(long=True, avg=0.0)
    missing.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls2[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert missing._exit_pending is True


def test_v3_unexpected_short_is_closed_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0, attrs=_entry())
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_restart_position_takes_profit_from_average_fill_without_safety_legs():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=80.0, high=121.9, close=100.0))
    assert ("close", "TEST", True) not in calls
    getattr(strategy, _SIZER).assert_not_called()  # no cycle state, so no safety leg
    strategy.on_bar(_v3_bar(low=110.0, high=122.0, close=120.0))
    assert ("close", "TEST", True) in calls
