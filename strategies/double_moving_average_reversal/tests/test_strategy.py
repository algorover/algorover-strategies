from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_moving_average_reversal.strategy import decide_action
from strategies.double_moving_average_reversal.strategy import DoubleMovingAverageReversalConfig
from strategies.double_moving_average_reversal.strategy import pine_round_positive
from strategies.double_moving_average_reversal.strategy import weighted_moving_average


class SignalHelperTest(unittest.TestCase):
    def test_weighted_moving_average_uses_newest_highest_weight(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_pine_length_rounding_preserves_source_lengths(self) -> None:
        self.assertEqual(pine_round_positive(7 / 2), 4)
        self.assertEqual(pine_round_positive(7**0.5), 3)

    def test_flat_entries_preserve_prediction_and_hull_directions(self) -> None:
        shared = {
            "position": "FLAT",
            "current_prediction": True,
            "close": 100.0,
            "delayed_high": 99.0,
            "delayed_low": 90.0,
        }
        self.assertEqual(
            decide_action(
                **shared,
                delayed_prediction=True,
                fast_hull=2.0,
                delayed_hull=1.0,
            ),
            "ENTER_LONG",
        )
        self.assertEqual(
            decide_action(
                **shared,
                delayed_prediction=False,
                fast_hull=1.0,
                delayed_hull=2.0,
            ),
            "ENTER_SHORT",
        )

    def test_positions_only_close_on_matching_delayed_extreme_condition(self) -> None:
        self.assertEqual(
            decide_action(
                position="SHORT",
                current_prediction=True,
                delayed_prediction=False,
                fast_hull=1.0,
                delayed_hull=2.0,
                close=89.0,
                delayed_high=110.0,
                delayed_low=90.0,
            ),
            "EXIT_SHORT",
        )
        self.assertEqual(
            decide_action(
                position="LONG",
                current_prediction=False,
                delayed_prediction=True,
                fast_hull=2.0,
                delayed_hull=1.0,
                close=111.0,
                delayed_high=110.0,
                delayed_low=90.0,
            ),
            "EXIT_LONG",
        )


class ConfigurationTest(unittest.TestCase):
    def test_fmz_defaults_are_explicitly_constructible(self) -> None:
        config = DoubleMovingAverageReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            decision_threshold=0.001,
            post_signal_delay=1,
            close_delay=5,
            hull_length=7,
        )
        self.assertEqual(config.decision_threshold, 0.001)
        self.assertEqual(config.post_signal_delay, 1)
        self.assertEqual(config.close_delay, 5)
        self.assertEqual(config.hull_length, 7)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DoubleMovingAverageReversalConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            decision_threshold=strategy["decision_threshold"],
            post_signal_delay=strategy["post_signal_delay"],
            close_delay=strategy["close_delay"],
            hull_length=strategy["hull_length"],
            order_fraction=strategy["order_fraction"],
            leverage=strategy["leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.hull_length + config.close_delay)



# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.double_moving_average_reversal import strategy as _module
from strategies.double_moving_average_reversal.strategy import DoubleMovingAverageReversal as _Strategy
from strategies.double_moving_average_reversal.strategy import DoubleMovingAverageReversalConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "double-moving-average-reversal"
_SIZER = "_quantity"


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
    config = _v3_config()
    _Strategy(config)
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


def _bar(*, open_=100.0, low=100.0, high=110.0, close=105.0):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), stop_loss_pct=10.0,
             attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(instrument_id="TEST", stop_loss_pct=stop_loss_pct)
    cfg.update(config)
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
            order=lambda client_order_id: None,
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_HARNESS_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


from nautilus_trader.model.enums import OrderSide as _OrderSide


def _HARNESS_ATTRS():
    return {"signal": _NS(update=lambda **kw: None), "_exit_pending": False}


def _with_action(action):
    return {"signal": _NS(update=lambda **kw: action)}


def test_v3_long_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_bar(low=90.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_v3_short_stop_closes_reduce_only_and_near_miss_does_not():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_bar(high=109.99))
    assert calls == []
    strategy.on_bar(_bar(high=110.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


@_pytest.mark.parametrize("action,side", [("ENTER_LONG", _OrderSide.BUY), ("ENTER_SHORT", _OrderSide.SELL)])
def test_v3_flat_entry_sizes_one_opening(action, side):
    strategy, calls, _ = _harness(attrs=_with_action(action))
    strategy.on_bar(_bar(close=105.0))
    strategy._quantity.assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == side


def test_v3_source_exit_is_reduce_only_and_pending_blocks_entry():
    strategy, calls, _ = _harness(short=True, avg=104.0, attrs=_with_action("EXIT_SHORT"))
    strategy.on_bar(_bar(high=105.0))
    assert calls == [("close", "TEST", True)]
    strategy._quantity.assert_not_called()
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_with_action("ENTER_LONG"))
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == []


def test_v3_historical_bars_never_trade():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_with_action("ENTER_LONG"))
    strategy._process_bar(_bar(low=50.0), allow_orders=False)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
