import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_ema_rsi_intraday import DynamicEmaRsiIntraday
from strategies.dynamic_ema_rsi_intraday import DynamicEmaRsiIntradayConfig
from strategies.dynamic_ema_rsi_intraday.strategy import bracket_prices
from strategies.dynamic_ema_rsi_intraday.strategy import crossover_direction
from strategies.dynamic_ema_rsi_intraday.strategy import crossover_exit_direction


class DynamicEmaRsiIntradayTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DynamicEmaRsiIntradayConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_period=12,
            ema_slow_period=26,
            rsi_period=14,
            rsi_overbought=70,
            rsi_oversold=30,
            stop_loss_percent=1.0,
            take_profit_percent=2.0,
            warmup_days=2,
        )
        strategy = DynamicEmaRsiIntraday(config)
        self.assertEqual(strategy.config.ema_fast_period, 12)
        self.assertEqual(strategy.config.ema_slow_period, 26)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.rsi_overbought, 70)
        self.assertEqual(strategy.config.rsi_oversold, 30)
        self.assertEqual(strategy.config.stop_loss_percent, 1.0)
        self.assertEqual(strategy.config.take_profit_percent, 2.0)
        self.assertEqual(strategy.config.order_fraction, 0.000400008)

    def test_entry_signal_preserves_cross_and_rsi_boundaries(self):
        self.assertEqual(crossover_direction(99, 100, 101, 100, 50.01), 1)
        self.assertEqual(crossover_direction(101, 100, 99, 100, 49.99), -1)
        self.assertEqual(crossover_direction(99, 100, 101, 100, 50.0), 0)
        self.assertEqual(crossover_direction(101, 100, 99, 100, 50.0), 0)
        self.assertEqual(crossover_direction(101, 100, 102, 100, 60.0), 0)

    def test_opposing_cross_exit_does_not_require_rsi_confirmation(self):
        self.assertEqual(crossover_exit_direction(99, 100, 101, 100), 1)
        self.assertEqual(crossover_exit_direction(101, 100, 99, 100), -1)
        self.assertEqual(crossover_exit_direction(99, 100, 99.5, 100), 0)

    def test_bracket_prices_preserve_source_direction(self):
        self.assertEqual(bracket_prices(OrderSide.BUY, 100.0, 1.0, 2.0), (99.0, 102.0))
        self.assertEqual(bracket_prices(OrderSide.SELL, 100.0, 1.0, 2.0), (101.0, 98.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        strategy_data = json.loads(path.read_text(encoding="utf-8"))["strategy"]
        config = DynamicEmaRsiIntradayConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        DynamicEmaRsiIntraday(config)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        longest_period = max(config.ema_fast_period, config.ema_slow_period, config.rsi_period)
        self.assertGreaterEqual(config.warmup_days * 24, longest_period)
        self.assertGreater(config.stop_loss_percent, 0)
        self.assertGreater(config.take_profit_percent, 0)

    def test_marketplace_manifest_uses_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "dynamic-ema-rsi-intraday")
        self.assertTrue(manifest["version"])


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dynamic_ema_rsi_intraday import strategy as _module
from strategies.dynamic_ema_rsi_intraday.strategy import DynamicEmaRsiIntraday as _Strategy
from strategies.dynamic_ema_rsi_intraday.strategy import DynamicEmaRsiIntradayConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "dynamic-ema-rsi-intraday"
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
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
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
    cfg = dict(instrument_id="TEST", bar_type="signal", stop_loss_percent=0.5, take_profit_percent=1.5)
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


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_ema_rsi_intraday.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)


def _cross(direction, rsi):
    prev_fast, fast = (99.0, 101.0) if direction > 0 else ((101.0, 99.0) if direction < 0 else (101.0, 102.0))
    return {
        "_update_indicators": lambda bar: None,
        "_indicators_ready": lambda: True,
        "_previous_fast": prev_fast,
        "_previous_slow": 100.0,
        "_ema_fast": _NS(value=fast),
        "_ema_slow": _NS(value=100.0),
        "_rsi": _NS(value=rsi),
    }


def _HARNESS_ATTRS():
    return {**_cross(0, 50.0), "_pending_reversal": None, "_exit_pending": False,
            "_restart_guard": lambda close: False}


def _bracket_harness(direction=0, rsi=50.0, **kw):
    strategy, calls, state = _harness(attrs=_cross(direction, rsi), **kw)
    strategy.order_factory = _NS(bracket=lambda **k: _NS(kind="bracket", **k))
    strategy.submit_order_list = lambda order_list: calls.append(("submit_list", order_list))
    return strategy, calls, state


def _lists(calls):
    return [call[1] for call in calls if call[0] == "submit_list"]


def test_v3_flat_confirmed_cross_sizes_one_bracket():
    strategy, calls, _ = _bracket_harness(1, 60.0)
    strategy.on_bar(_bar(close=100.0))
    strategy._quantity.assert_called_once_with(100.0)
    (bracket,) = _lists(calls)
    assert bracket.order_side == _OrderSide.BUY and bracket.quantity == 3.0
    assert bracket.sl_trigger_price == _pytest.approx(99.5)
    assert bracket.tp_price == _pytest.approx(101.5)


def test_v3_unconfirmed_opposing_cross_only_closes_reduce_only():
    strategy, calls, _ = _bracket_harness(-1, 55.0, long=True)
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._pending_reversal is None
    strategy._quantity.assert_not_called()


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_orders():
    strategy, calls, state = _bracket_harness(-1, 40.0, long=True)
    strategy.on_bar(_bar(close=105.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy._quantity.assert_not_called()  # never sized while the long is open
    assert strategy._pending_reversal == (_OrderSide.SELL, 105.0)
    strategy.on_order_canceled(object())
    strategy._quantity.assert_not_called()
    state.long, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    strategy._quantity.assert_called_once_with(105.0)
    assert _lists(calls)[-1].order_side == _OrderSide.SELL
    assert strategy._pending_reversal is None


def test_v3_stale_reversal_dropped_on_next_bar_and_stop_closes_reduce_only():
    strategy, calls, _ = _bracket_harness(0, 50.0, long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_bar(_bar())
    assert strategy._pending_reversal is None
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def _restart_harness(**kw):
    strategy, calls, state = _harness(**kw)
    strategy.order_factory = _NS(stop_market=lambda **k: _NS(kind="stop", **k),
                                 limit=lambda **k: _NS(kind="limit", **k))
    return strategy, calls, state


def test_v3_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    target_left = _NS(is_reduce_only=True, order_type=_module.OrderType.LIMIT)
    strategy, calls, _ = _restart_harness(short=True, avg=100.0, qty=2.0, open_orders=[target_left])
    assert _Strategy._restart_guard(strategy, 100.2) is False
    assert calls[0] == ("cancel_order", target_left)
    stop, target = _submitted(calls)
    assert stop.kind == "stop" and stop.trigger_price == _pytest.approx(100.5) and stop.reduce_only is True
    assert stop.order_side == _OrderSide.BUY and stop.quantity == 2.0
    assert target.price == _pytest.approx(98.5) and target.reduce_only is True
    resting = _NS(is_reduce_only=True, order_type=_module.OrderType.STOP_MARKET)
    strategy, calls, _ = _restart_harness(long=True, open_orders=[resting])
    assert _Strategy._restart_guard(strategy, 100.0) is False and calls == []
    strategy, calls, _ = _restart_harness(long=True)
    strategy.cache.orders_inflight = lambda **k: [object()]
    assert _Strategy._restart_guard(strategy, 100.0) is False and calls == []
    strategy, calls, _ = _restart_harness(open_orders=[target_left])
    assert _Strategy._restart_guard(strategy, 100.0) is False
    assert calls == [("cancel_order", target_left)]


def test_v3_restart_without_record_or_crossed_stop_latches_close():
    strategy, calls, state = _restart_harness(long=True)
    state.positions = []
    assert _Strategy._restart_guard(strategy, 100.0) is True
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, state = _restart_harness(long=True, avg=100.0)
    assert _Strategy._restart_guard(strategy, 99.5) is True
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions = False, []
    assert _Strategy._restart_guard(strategy, 99.5) is False and strategy._exit_pending is False
