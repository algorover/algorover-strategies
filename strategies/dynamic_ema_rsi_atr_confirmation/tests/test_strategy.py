import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_ema_rsi_atr_confirmation import DynamicEmaRsiAtrConfirmation
from strategies.dynamic_ema_rsi_atr_confirmation import DynamicEmaRsiAtrConfirmationConfig
from strategies.dynamic_ema_rsi_atr_confirmation.strategy import crossover_signal
from strategies.dynamic_ema_rsi_atr_confirmation.strategy import risk_sized_quantity


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct(self) -> None:
        config = DynamicEmaRsiAtrConfirmationConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_length=9,
            ema_slow_length=21,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            atr_length=14,
            risk_percent=1.0,
            stop_atr_multiple=1.5,
            take_profit_atr_multiple=3.0,
            warmup_days=3,
        )
        strategy = DynamicEmaRsiAtrConfirmation(config)
        self.assertEqual(strategy.config.ema_fast_length, 9)
        self.assertEqual(strategy.config.take_profit_atr_multiple, 3.0)

    def test_signal_direction_and_strict_rsi_gates(self) -> None:
        self.assertEqual(crossover_signal(9.0, 10.0, 11.0, 10.0, 69.9, 70.0, 30.0), 1)
        self.assertEqual(crossover_signal(11.0, 10.0, 9.0, 10.0, 30.1, 70.0, 30.0), -1)
        self.assertEqual(crossover_signal(9.0, 10.0, 11.0, 10.0, 70.0, 70.0, 30.0), 0)
        self.assertEqual(crossover_signal(11.0, 10.0, 9.0, 10.0, 30.0, 70.0, 30.0), 0)

    def test_atr_risk_sizing_matches_source_formula(self) -> None:
        quantity = risk_sized_quantity(100_000.0, 1.0, 100.0, 1.5)
        self.assertAlmostEqual(quantity or 0.0, 1000.0 / 150.0)
        self.assertIsNone(risk_sized_quantity(100_000.0, 1.0, 0.0, 1.5))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DynamicEmaRsiAtrConfirmationConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dynamic_ema_rsi_atr_confirmation import strategy as _module
from strategies.dynamic_ema_rsi_atr_confirmation.strategy import DynamicEmaRsiAtrConfirmation as _Strategy
from strategies.dynamic_ema_rsi_atr_confirmation.strategy import DynamicEmaRsiAtrConfirmationConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "dynamic-ema-rsi-atr-confirmation"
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
    assert definitions["stop_atr_multiple"]["constraints"]["minimum"] > 0
    assert strategy["order_fraction"] * strategy["max_size_multiplier"] <= strategy["max_total_exposure_fraction"]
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
        {"order_fraction": 0.6, "max_size_multiplier": 2.0},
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
    cfg = dict(instrument_id="TEST", initial_capital=100000.0, leverage=1.0, order_fraction=0.4,
               risk_percent=1.0, stop_atr_multiple=1.5, take_profit_atr_multiple=3.0,
               max_size_multiplier=2.0)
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
    return {
        "_advance": lambda bar, emit_signal: (0, bar.close.as_double(), 1.0),
        "_stop_price": 0.0,
        "_take_profit_price": 0.0,
        "_pending_reversal": None,
        "_exit_pending": False,
    }


def _signal(signal, atr=1.0):
    return {"_advance": lambda bar, emit_signal: (signal, bar.close.as_double(), atr)}


def test_v3_atr_risk_size_is_a_bounded_multiplier():
    strategy, calls, _ = _harness(attrs=_signal(1, atr=2.0))
    # risk notional = 100000 * 1% * 100 / (2 * 1.5) = 33333.33; base = 40000
    assert strategy._size_multiplier(100.0, 2.0) == _pytest.approx(33333.333 / 40000.0)
    # a tight ATR would exceed the bound and is clamped to max_size_multiplier
    assert strategy._size_multiplier(100.0, 0.1) == 2.0
    strategy.on_bar(_bar(close=100.0))
    strategy._quantity.assert_called_once()
    price, multiplier = strategy._quantity.call_args.args
    assert price == 100.0 and multiplier == _pytest.approx(33333.333 / 40000.0)
    (entry,) = _submitted(calls)
    assert entry.order_side == _OrderSide.BUY
    assert strategy._stop_price == 97.0 and strategy._take_profit_price == 106.0


def test_v3_maximum_multiplier_stays_inside_exposure_cap(capsys):
    strategy = _sizing_strategy(order_fraction=0.4, max_total_exposure_fraction=0.8, max_equivalent_leverage=1.0)
    snapshot = _NS(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = _Strategy._quantity(strategy, 100.0, 2.0)
    assert float(quantity) == _pytest.approx(80000.0 / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"


def test_v3_same_side_signal_does_not_add():
    strategy, calls, _ = _harness(long=True, attrs=_signal(1))
    strategy.on_bar(_bar(low=100.0, high=101.0))
    strategy._quantity.assert_not_called()
    assert calls == []


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_signal(-1))
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == []


def test_v3_bracket_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, attrs=_signal(1))
    strategy._stop_price, strategy._take_profit_price = 97.0, 106.0
    strategy.on_bar(_bar(low=97.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=99.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, attrs=_signal(1))
    strategy.on_bar(_bar(low=99.0, high=100.0, close=100.0))
    assert calls == [("close", "TEST", True)]
    strategy._quantity.assert_not_called()  # never sized while the short is open
    strategy.on_order_canceled(object())
    strategy._quantity.assert_not_called()
    state.short, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()
    state.orders = []
    strategy.on_position_closed(object())
    strategy._quantity.assert_called_once()
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY
    assert strategy._pending_reversal is None


def test_v3_restart_rebuilds_bracket_from_avg_px_open_then_stop_triggers():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs=_signal(0, atr=2.0))
    strategy.on_bar(_bar(low=97.5, high=101.0, close=99.0))
    assert calls == []
    assert (strategy._stop_price, strategy._take_profit_price) == (97.0, 106.0)
    strategy.on_bar(_bar(low=97.0, high=99.0, close=98.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    strategy._quantity.assert_not_called()


@_pytest.mark.parametrize("missing", ["record", "atr"])
def test_v3_restart_without_record_or_atr_latch_closes_without_entry(missing):
    strategy, calls, state = _harness(short=True, attrs=_signal(1, atr=None if missing == "atr" else 1.0))
    if missing == "record":
        state.positions = []
    strategy.on_bar(_bar(low=99.0, high=100.0, close=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    strategy._quantity.assert_not_called()


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0, 1.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls
