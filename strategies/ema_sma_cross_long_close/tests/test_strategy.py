import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_sma_cross_long_close import strategy as module
from strategies.ema_sma_cross_long_close.strategy import EmaSmaCrossLongClose, EmaSmaCrossLongCloseConfig

import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_sma_cross_long_close import EmaSmaCrossLongClose, EmaSmaCrossLongCloseConfig


PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-sma-cross-long-close"
CLS = EmaSmaCrossLongClose


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> EmaSmaCrossLongCloseConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaSmaCrossLongCloseConfig(**values)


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
    # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
    assert config.leverage * config.order_fraction == pytest.approx(0.3, rel=1e-3)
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
    assert manifest["taxonomy"]["directionality"] == "long_only"
    assert profile["benchmark_directionality"] == "long_only"
    assert profile["shorting_supported"] is False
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
    strategy._qty = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


# ---------------------------------------------------- original signal tests

def _bar(close: float, ts: int, *, bar_type: BarType | None = None) -> Bar:
    bar_type = bar_type or BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + 10:.1f}"),
        low=Price.from_str(f"{close - 10:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaSmaCrossLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_ema_length, 9)

    def test_indicator_path_warms(self) -> None:
        config = EmaSmaCrossLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_ema_length=3,
            slow_sma_length=5,
        )
        strategy = EmaSmaCrossLongClose(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.5) * 80.0
            enter_long, close_long = strategy._advance(_bar(close, i + 1), trade=False)
            self.assertIsInstance(enter_long, bool)
            self.assertIsInstance(close_long, bool)


# --------------------------------------------------------- behaviour


def _signals(strategy, enter=False, exit_=False):
    strategy._advance = lambda bar, trade: (enter, exit_)


def test_percent_stop_from_average_fill_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _signals(strategy, enter=True)
    strategy.on_bar(_sbar(low=95.0, high=101.0))  # 5% below 100
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_sbar(low=99.0))
    assert ("close", "TEST", True) in calls
    state.long, state.orders = False, [object()]
    calls.clear()
    strategy.on_bar(_sbar())
    assert calls == [("cancel_all", "TEST")] and strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_sbar())
    assert strategy._exit_pending is False
    strategy._qty.assert_not_called()


def test_stop_not_hit_just_above_threshold():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _signals(strategy)
    strategy.on_bar(_sbar(low=95.01))
    assert calls == [] and strategy._exit_pending is False


def test_restart_stop_rebuilt_from_average_fill():
    # Fresh instance (no in-memory entry state) holding a long: the stop still applies.
    strategy, calls, _ = _harness(long=True, avg=200.0)
    _signals(strategy)
    strategy.on_bar(_sbar(low=189.0, high=201.0, close=195.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_position_without_strategy_record_is_closed():
    strategy, calls, _ = _harness(long=True)
    strategy.cache.positions_open = lambda **kw: []
    _signals(strategy)
    strategy.on_bar(_sbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_cross_exit_closes_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _signals(strategy, exit_=True)
    strategy.on_bar(_sbar(low=99.0))
    assert calls == [("close", "TEST", True)]
    strategy._qty.assert_not_called()


def test_flat_entry_sizes_once_and_existing_long_does_not_add():
    strategy, calls, _ = _harness()
    _signals(strategy, enter=True)
    strategy.on_bar(_sbar(close=105.0))
    strategy._qty.assert_called_once_with(105.0)
    assert _submitted(calls)[0].order_side == OrderSide.BUY
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _signals(strategy, enter=True)
    strategy.on_bar(_sbar(low=99.0))
    strategy._qty.assert_not_called()


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    _signals(strategy, enter=True)
    strategy.on_bar(_sbar())
    strategy._qty.assert_not_called()
    assert calls == []


# EP-508：历史与实时共用一次性消费规则，指标和交易决策都不能回放旧 Bar。
def _indicator_snapshot(strategy):
    return (strategy._fast.value, strategy._slow.value, strategy._prev_fast,
            strategy._prev_slow, strategy._fast.initialized, strategy._slow.initialized)


def _warmed_bars(**options):
    strategy, calls, state = _harness(**options)
    bars = [_bar(100.0 + math.sin(i / 3.0) * 10.0, (i + 1) * 60_000_000_000) for i in range(31)]
    strategy.signal_bar_type = bars[0].bar_type
    for bar in bars[:30]:
        strategy.on_historical_data(bar)
    assert calls == []  # 历史预热只能更新指标，不能发出交易命令。
    return strategy, calls, state, bars


@pytest.mark.parametrize("scenario", ["history_live_overlap", "late_history", "late_live", "duplicate_live", "revision"])
def test_repeated_or_old_bar_does_not_advance_indicators(scenario):
    strategy, calls, _, bars = _warmed_bars()
    if scenario in {"late_history", "late_live", "duplicate_live"}:
        strategy.on_bar(bars[30])
    before = _indicator_snapshot(strategy)
    calls.clear()
    if scenario == "late_history":
        strategy.on_historical_data(bars[24])
    elif scenario == "late_live":
        strategy.on_bar(bars[24])
    elif scenario == "duplicate_live":
        strategy.on_bar(bars[30])
    elif scenario == "revision":
        strategy.on_bar(_bar(50.0, bars[29].ts_event))
    else:
        strategy.on_bar(bars[29])
    assert _indicator_snapshot(strategy) == before
    assert calls == []


def test_stale_bar_cannot_trigger_a_price_stop():
    strategy, calls, _, bars = _warmed_bars(long=True, avg=100.0)
    before = _indicator_snapshot(strategy)
    strategy.on_bar(_bar(50.0, bars[29].ts_event))  # 旧价格若被采用，会错误触发 5% 止损。
    assert calls == [] and strategy._exit_pending is False
    assert _indicator_snapshot(strategy) == before


def test_next_unique_bar_matches_ordered_reference_after_ignored_inputs():
    strategy, calls, _, bars = _warmed_bars()
    reference, reference_calls, _, _ = _warmed_bars()
    strategy.on_bar(bars[29])
    strategy.on_historical_data(bars[24])
    calls.clear()
    strategy.on_bar(bars[30])
    reference.on_bar(bars[30])
    assert _indicator_snapshot(strategy) == _indicator_snapshot(reference)
    assert calls == reference_calls


def test_repeated_warmup_bar_cannot_initialize_sma_early():
    strategy, calls, _ = _harness()
    for ts in range(1, 21):
        strategy._advance(_bar(float(ts + 100), ts), trade=False)
    assert not strategy._slow.initialized
    before = _indicator_snapshot(strategy)
    assert strategy._advance(_bar(50.0, 20), trade=False) is None
    assert _indicator_snapshot(strategy) == before
    strategy._advance(_bar(121.0, 21), trade=False)
    assert strategy._slow.initialized
    assert calls == []


def test_reset_accepts_zero_timestamp_and_foreign_bar_does_not_move_watermark():
    strategy, calls, _ = _harness()
    strategy.on_bar(_sbar(ts=0))
    before = _indicator_snapshot(strategy)
    strategy.on_bar(_sbar(ts=1000, bar_type="other"))
    strategy.on_bar(_sbar(ts=0, close=50.0))
    assert _indicator_snapshot(strategy) == before
    strategy.on_reset()
    assert strategy._last_consumed_bar_ts is None
    strategy.on_bar(_sbar(ts=0))
    assert strategy._last_consumed_bar_ts == 0
    assert _indicator_snapshot(strategy) == before
    assert calls == []


def test_exit_latch_continues_on_next_unique_bar_without_new_entry():
    strategy, calls, _ = _harness(long=True)
    strategy._exit_pending = True
    strategy.on_bar(_sbar(ts=1, low=99.0))
    expected = [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert calls == expected
    calls.clear()
    strategy.on_bar(_sbar(ts=1, low=99.0))
    assert calls == []
    strategy.on_bar(_sbar(ts=2, low=99.0))
    assert calls == expected and strategy._exit_pending
    strategy._qty.assert_not_called()


def test_native_history_and_live_dispatch_consume_each_bar_once():
    # 使用真实 Actor 分发；只在交易及订阅边界截断 IO，不替换指标或消费逻辑。
    from nautilus_trader.common.component import MessageBus, TestClock
    from nautilus_trader.model.identifiers import TraderId
    from nautilus_trader.portfolio.portfolio import Portfolio
    from nautilus_trader.test_kit.stubs.component import TestComponentStubs

    class Probe(CLS):
        def on_start(self):
            self.instrument = object()

        def on_stop(self):
            pass

        def _has_pending(self):
            return False

        def _enter(self, side, price):
            self.actions.append((side, price))

    clock = TestClock()
    trader = TraderId("EP508-001")
    bus = MessageBus(trader_id=trader, clock=clock)
    cache = TestComponentStubs.cache()
    portfolio = Portfolio(msgbus=bus, cache=cache, clock=clock)
    # 工单的 INTERNAL 分钟线只用于合成回调，不连接 Upbit 或断言实际挂牌。
    internal = BarType.from_str("HYPE-USDT.UPBIT-1-MINUTE-LAST-INTERNAL")
    bars = [_bar(100.0 + math.sin(i / 3.0) * 10.0, (i + 1) * 60_000_000_000, bar_type=internal) for i in range(31)]
    strategy = Probe(_config_from_preset(instrument_id=bars[0].bar_type.instrument_id, bar_type=bars[0].bar_type))
    strategy.actions = []
    strategy.register(trader_id=trader, portfolio=portfolio, msgbus=bus, cache=cache, clock=clock)
    strategy.start()
    try:
        for bar in bars[:30]:
            strategy.handle_historical_data(bar)
        assert strategy.actions == []
        before = _indicator_snapshot(strategy)
        strategy.handle_bar(bars[29])
        assert _indicator_snapshot(strategy) == before and strategy.actions == []
        strategy.handle_bar(bars[30])
        before = _indicator_snapshot(strategy)
        actions = list(strategy.actions)
        strategy.handle_historical_data(bars[24])
        assert _indicator_snapshot(strategy) == before and strategy.actions == actions
    finally:
        strategy.dispose()
