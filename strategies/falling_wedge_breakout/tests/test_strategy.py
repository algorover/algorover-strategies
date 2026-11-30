import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.falling_wedge_breakout import FallingWedgeBreakout
from strategies.falling_wedge_breakout import FallingWedgeBreakoutConfig
from strategies.falling_wedge_breakout.strategy import _FallingWedgeSignals


class FallingWedgeSignalTests(unittest.TestCase):
    def test_falling_wedge_breakout_matches_close_crossover(self):
        signals = _FallingWedgeSignals(left=1, right=1)
        bars = [
            (9.0, 7.0, 8.0),
            (10.0, 7.0, 9.0),
            (9.0, 6.0, 7.0),
            (7.5, 7.0, 7.2),
            (8.0, 6.0, 7.5),
            (7.0, 5.0, 6.5),
            (6.5, 6.0, 6.5),
            (8.0, 6.5, 7.5),
        ]

        results = [signals.update(high, low, close) for high, low, close in bars]

        self.assertFalse(any(result.breakout for result in results[:-1]))
        self.assertTrue(results[-1].breakout)
        self.assertAlmostEqual(results[-1].upper_line, 6.0)

    def test_non_wedge_does_not_break_out(self):
        signals = _FallingWedgeSignals(left=1, right=1)
        bars = [
            (9.0, 5.0, 7.0),
            (10.0, 6.0, 9.0),
            (9.0, 5.0, 7.0),
            (8.0, 6.0, 7.0),
            (9.0, 7.0, 8.0),
            (8.0, 6.0, 7.0),
            (10.0, 7.0, 9.5),
        ]

        results = [signals.update(high, low, close) for high, low, close in bars]

        self.assertFalse(any(result.breakout for result in results))


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = FallingWedgeBreakoutConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            pivot_left=5,
            pivot_right=5,
            take_profit_percent=20.0,
            stop_loss_percent=2.0,
        )

        strategy = FallingWedgeBreakout(config)

        self.assertEqual(strategy.config.pivot_left, 5)
        self.assertEqual(strategy.config.pivot_right, 5)
        self.assertEqual(strategy.config.take_profit_percent, 20.0)
        self.assertEqual(strategy.config.stop_loss_percent, 2.0)

    def test_fmz_pivot_limit_is_enforced(self):
        config = FallingWedgeBreakoutConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            pivot_left=21,
        )

        with self.assertRaisesRegex(ValueError, "pivot_left and pivot_right must be <= 20"):
            FallingWedgeBreakout(config)

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = FallingWedgeBreakoutConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )

        FallingWedgeBreakout(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.pivot_left + config.pivot_right + 1)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            values["bar_type"],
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

from strategies.falling_wedge_breakout import strategy as _module
from strategies.falling_wedge_breakout.strategy import FallingWedgeBreakout as _Strategy
from strategies.falling_wedge_breakout.strategy import FallingWedgeBreakoutConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "falling-wedge-breakout"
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
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_percent',):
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
        {"stop_loss_percent": 100.0},
        {"stop_loss_percent": 0.05},
        {"pivot_left": 21},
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
    preset = dict(_v3_preset()["strategy"])
    preset.update(instrument_id="TEST", bar_type="signal")
    preset.update(config)
    strategy = _NS(
        config=_NS(**preset),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0,
                       price_increment=_NS(as_double=lambda: 0.01)),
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
    return {"_exit_pending": False, "_entry_reference_price": None,
            "_advance": lambda *args, **kwargs: _NS(breakout=False)}


def _breakout():
    return {"_advance": lambda *args, **kwargs: _NS(breakout=True)}


def test_v3_legacy_fixed_quantity_maps_to_median_price_fraction():
    strategy = _v3_preset()["strategy"]
    assert strategy["order_fraction"] == _pytest.approx(1.0 * 63924.6 / 100000.0, abs=1e-4)
    assert strategy["max_total_exposure_fraction"] >= strategy["order_fraction"] * 1.2


def test_v3_flat_breakout_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_breakout())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert "reduce_only" not in vars(submitted[0])
    assert strategy._entry_reference_price == 105.0


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_breakout())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_repeat_breakout_while_long_refreshes_reference_without_opening():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={**_breakout(), "_entry_reference_price": 100.0})
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and strategy._entry_reference_price == 105.0


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness(attrs=_breakout())
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_stop_from_entry_reference_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs={"_entry_reference_price": 100.0})
    strategy.on_bar(_v3_bar(low=98.01, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=98.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_take_profit_closes_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={"_entry_reference_price": 100.0})
    strategy.on_bar(_v3_bar(low=100.0, high=120.0, close=119.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_long_reanchors_on_average_fill_or_fails_closed():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=100.0, close=100.0))
    assert strategy._entry_reference_price == 100.0
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=97.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    missing, calls2, _ = _harness(long=True, avg=0.0)
    missing.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls2[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert missing._exit_pending is True


def test_v3_unexpected_short_is_closed_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0, attrs=_breakout())
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
