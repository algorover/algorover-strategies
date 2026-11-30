import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_sma_pivot_trend import strategy as module
from strategies.ema_sma_pivot_trend.strategy import EmaSmaPivotTrend, EmaSmaPivotTrendConfig

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_sma_pivot_trend.strategy import EmaSmaPivotSignalState
from strategies.ema_sma_pivot_trend.strategy import EmaSmaPivotTrendConfig
from strategies.ema_sma_pivot_trend.strategy import PineEma
from strategies.ema_sma_pivot_trend.strategy import SignalDirection


PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-sma-pivot-trend"
CLS = EmaSmaPivotTrend


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> EmaSmaPivotTrendConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaSmaPivotTrendConfig(**values)


def test_recommended_preset_is_loadable_and_consistent():
    preset = _preset()
    config = _config_from_preset()
    CLS(config)
    market = preset["backtest"]["markets"][0]
    venue = preset["backtest"]["venues"][market["venue"]]
    assert str(config.instrument_id) == market["instrument_id"]
    assert str(config.bar_type) == market["bar_type"]
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity", "entry_quantity"):
        assert legacy not in preset["strategy"]
    assert config.initial_capital == venue["starting_balance"]
    assert config.leverage == venue["default_leverage"]
    # Legacy fixed 1 BTC at the 2026-05-22..08-19 median close 63924.60 on 100000 x 10.
    assert config.leverage * config.order_fraction == pytest.approx(0.6392, rel=1e-3)
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0
    assert config.max_equivalent_leverage >= config.leverage


def test_manifest_declarations_match_preset():
    manifest = _manifest()
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert list(definitions) == list(preset["strategy"])
    for item in definitions.values():
        assert set(item) <= {"name", "path", "role", "value_source", "editable", "value_type",
                              "unit", "constraints", "description"}
        assert item["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private"
    assert envelope["editable"] is False
    for name in ('stop_loss_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = preset["strategy"]["leverage"]
    assert profile["default_leverage"] == leverage
    assert profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["benchmark_directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == leverage
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"leverage": 0.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(_preset()["strategy"])
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction
    )


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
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
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# --------------------------------------------------------- order-path harness


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _sbar(low=100.0, high=110.0, close=105.0, open_=104.0, bar_type="signal", ts=0):
    return SimpleNamespace(
        bar_type=bar_type, low=_num(low), high=_num(high), close=_num(close), open=_num(open_),
        ts_event=ts,
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), close_fills=False, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, avg=avg, orders=list(open_orders))

    def close_all(ident, reduce_only=False):
        calls.append(("close", ident, reduce_only))
        if close_fills:
            state.long = state.short = False
            strategy.on_position_closed(object())

    values = dict(_preset()["strategy"])
    values.update(instrument_id="TEST", bar_type="signal")
    values.update(config)
    real = CLS(_config_from_preset())
    strategy = SimpleNamespace(**vars(real))
    vars(strategy).update(
        config=SimpleNamespace(**values),
        id="strategy",
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=_num(3.0))]
                if (state.long or state.short) else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
            bracket=lambda **kw: SimpleNamespace(kind="bracket", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        submit_order_list=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=close_all,
        log=SimpleNamespace(warning=lambda *a, **k: None, error=lambda *a, **k: None,
                            info=lambda *a, **k: None),
    )
    for attr in ("signal_bar_type", "base_bar_type"):
        if attr in vars(strategy):
            setattr(strategy, attr, "signal")
    for klass in reversed(CLS.__mro__):
        if klass.__module__ != module.__name__:
            continue
        for name, value in vars(klass).items():
            if isinstance(value, FunctionType) and name not in ("__init__",):
                setattr(strategy, name, MethodType(value, strategy))
            elif isinstance(value, staticmethod):
                setattr(strategy, name, value.__func__)
    strategy._qty = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


# ---------------------------------------------------- original signal tests

class PineEmaTest(unittest.TestCase):
    def test_uses_simple_average_seed_then_recursive_updates(self) -> None:
        ema = PineEma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(6.0), 4.0)


class SignalStateTest(unittest.TestCase):
    def test_source_defaults_and_recent_pivot_gate_long_signal(self) -> None:
        state = EmaSmaPivotSignalState(pivot_period=2, sma1_length=8, sma2_length=21)
        closes = [100.0 - index for index in range(45)] + [56.0 + index * 8.0 for index in range(10)]
        signals = []
        for index, close in enumerate(closes):
            high = close + 1.0
            low = close - 1.0
            if index == 48:
                high += 30.0
            signal = state.update(high, low, close)
            if signal is not None:
                signals.append(signal)

        self.assertIn(SignalDirection.LONG, signals)

    def test_crossover_is_rejected_more_than_three_bars_after_pivot(self) -> None:
        state = EmaSmaPivotSignalState(pivot_period=1, sma1_length=1, sma2_length=1)
        closes = [100.0 - index for index in range(30)] + [71.0] * 5 + [90.0, 110.0, 130.0]
        signals = []
        for index, close in enumerate(closes):
            high = close + 1.0
            low = close - 1.0
            if index == 22:
                high += 20.0
            signal = state.update(high, low, close)
            if signal is not None:
                signals.append(signal)

        self.assertEqual(signals, [])


class DefaultConfigTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = EmaSmaPivotTrendConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            pivot_period=strategy["pivot_period"],
            sma1_length=strategy["sma1_length"],
            sma2_length=strategy["sma2_length"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 42)


# --------------------------------------------------------- behaviour


def _signal(strategy, direction=None):
    strategy._update_signal = lambda bar: direction


def test_flat_signal_sizes_one_entry():
    strategy, calls, _ = _harness()
    _signal(strategy, SignalDirection.SHORT)
    strategy.on_bar(_sbar(close=64000.0))
    strategy._qty.assert_called_once_with(64000.0)
    (order,) = _submitted(calls)
    assert order.order_side == OrderSide.SELL and order.quantity == 3.0


def test_same_side_or_pending_order_does_not_add():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _signal(strategy, SignalDirection.LONG)
    strategy.on_bar(_sbar(low=99.0))
    assert calls == []
    strategy, calls, _ = _harness(open_orders=[object()])
    _signal(strategy, SignalDirection.LONG)
    strategy.on_bar(_sbar())
    strategy._qty.assert_not_called()


def test_reversal_does_not_open_while_opposite_side_open():
    strategy, calls, _ = _harness(short=True, avg=105.0)
    _signal(strategy, SignalDirection.LONG)
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=104.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy._qty.assert_not_called()
    assert strategy._pending_entry == (SignalDirection.LONG, 104.0)
    strategy.on_order_canceled(object())
    strategy._qty.assert_not_called()


def test_reversal_opens_after_flat_with_no_orders():
    strategy, calls, _ = _harness(short=True, avg=105.0, close_fills=True)
    _signal(strategy, SignalDirection.LONG)
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=104.0))
    strategy._qty.assert_called_once_with(104.0)
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert _submitted(calls)[0].order_side == OrderSide.BUY
    assert strategy._pending_entry is None


def test_fill_stop_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _signal(strategy, SignalDirection.LONG)
    strategy.on_bar(_sbar(low=90.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    state.long, state.orders = False, [object()]
    calls.clear()
    strategy.on_bar(_sbar())
    assert calls == [("cancel_all", "TEST")] and strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_sbar())
    assert strategy._exit_pending is False
    strategy._qty.assert_not_called()


def test_short_stop_not_hit_just_below_threshold():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _signal(strategy)
    strategy.on_bar(_sbar(low=100.0, high=109.99))
    assert calls == []


def test_restart_stop_rebuilt_from_average_fill():
    strategy, calls, _ = _harness(short=True, avg=60000.0)
    _signal(strategy)
    strategy.on_bar(_sbar(low=62000.0, high=66000.0, close=65000.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
