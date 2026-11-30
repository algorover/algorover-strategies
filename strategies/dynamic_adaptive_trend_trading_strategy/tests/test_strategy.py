import json
import math
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_adaptive_trend_trading_strategy import (
    DynamicAdaptiveTrendTradingStrategy,
    DynamicAdaptiveTrendTradingStrategyConfig,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = DynamicAdaptiveTrendTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_period=10,
            slow_period=20,
            stop_loss_percent=2.0,
        )
        strategy = DynamicAdaptiveTrendTradingStrategy(config)
        self.assertEqual(strategy.config.fast_period, 10)
        self.assertEqual(strategy.config.slow_period, 20)
        self.assertEqual(strategy.config.stop_loss_percent, 2.0)

    def test_sma_cross_signals_preserve_direction(self):
        config = DynamicAdaptiveTrendTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_period=2,
            slow_period=3,
        )
        strategy = DynamicAdaptiveTrendTradingStrategy(config)
        signals = [
            strategy._advance(_bar(close, index + 1), trade=True)
            for index, close in enumerate([3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0])
        ]
        self.assertIn((True, False), signals)
        self.assertIn((False, True), signals)

    def test_indicator_warmup_accepts_source_periods(self):
        config = DynamicAdaptiveTrendTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DynamicAdaptiveTrendTradingStrategy(config)
        for index in range(24):
            close = 100.0 + math.sin(index / 3.0)
            strategy._advance(_bar(close, index + 1), trade=False)
        self.assertTrue(strategy._fast.initialized)
        self.assertTrue(strategy._slow.initialized)

    def test_default_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = DynamicAdaptiveTrendTradingStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_period=strategy_data["fast_period"],
            slow_period=strategy_data["slow_period"],
            stop_loss_percent=strategy_data["stop_loss_percent"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        DynamicAdaptiveTrendTradingStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertTrue(strategy_data["bar_type"].startswith(f"{strategy_data['instrument_id']}-"))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dynamic_adaptive_trend_trading_strategy",
        )
        self.assertIs(descriptor.strategy_cls, DynamicAdaptiveTrendTradingStrategy)
        self.assertIs(descriptor.config_cls, DynamicAdaptiveTrendTradingStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_adaptive_trend_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicAdaptiveTrendTradingStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-adaptive-trend-trading-strategy"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, short=False, inflight=False, orders=True, signals=(False, False)):
    calls = []
    store = {"positions": [object()] if (long or short) else [], "orders": orders}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: inflight,
        _has_any_orders=lambda: store["orders"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_with_stop=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_try_deferred_entry"):
        setattr(stub, name, MethodType(getattr(DynamicAdaptiveTrendTradingStrategy, name), stub))
    return stub, calls, store


def _market_bar(close):
    return SimpleNamespace(bar_type=V3_BAR, close=SimpleNamespace(as_double=lambda: close))


def _closed_event():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


def test_flip_cancels_stop_closes_and_opens_only_when_flat_without_orders():
    stub, calls, store = _bar_stub(short=True, signals=(True, False))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    DynamicAdaptiveTrendTradingStrategy.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "enter"]
    store["positions"] = []
    DynamicAdaptiveTrendTradingStrategy.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "enter"]
    store["orders"] = False
    DynamicAdaptiveTrendTradingStrategy.on_order_canceled(stub, _closed_event())
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_flat_entry_places_order_with_stop_through_sizing_path():
    stub, calls, _ = _bar_stub(orders=False, signals=(False, True))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(99.0))
    assert calls[-1] == ("enter", OrderSide.SELL, 99.0)


def test_position_without_resting_stop_is_closed_and_latched():
    stub, calls, _ = _bar_stub(long=True, orders=False, signals=(True, False))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_blocks_entries_until_flat_without_orders():
    stub, calls, store = _bar_stub(orders=True, signals=(True, False))
    stub._exit_pending = True
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    store["orders"] = False
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_inflight_or_conflicting_signals_do_not_trade():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub, _market_bar(100.0))
    stub2, calls2, _ = _bar_stub(inflight=True, orders=False, signals=(True, False))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub2, _market_bar(100.0))
    stub3, calls3, _ = _bar_stub(orders=False, signals=(True, True))
    DynamicAdaptiveTrendTradingStrategy.on_bar(stub3, _market_bar(100.0))
    assert calls == [] and calls2 == [] and calls3 == []


def test_entry_submits_market_then_reduce_only_stop_with_sized_quantity():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_percent=2.0),
        instrument=SimpleNamespace(make_price=lambda raw: round(raw, 4)),
        _qty=lambda price: 5.0,
        order_factory=SimpleNamespace(
            market=lambda **kw: ("market", kw),
            stop_market=lambda **kw: ("stop", kw),
        ),
        submit_order=submitted.append,
    )
    DynamicAdaptiveTrendTradingStrategy._enter_with_stop(stub, OrderSide.BUY, 100.0)
    assert [o[0] for o in submitted] == ["market", "stop"]
    stop = submitted[1][1]
    assert stop["reduce_only"] is True and stop["quantity"] == 5.0
    assert stop["order_side"] == OrderSide.SELL and stop["trigger_price"] == 98.0
    rejected = []
    stub._qty = lambda price: None
    stub.submit_order = rejected.append
    DynamicAdaptiveTrendTradingStrategy._enter_with_stop(stub, OrderSide.BUY, 100.0)
    assert rejected == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicAdaptiveTrendTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicAdaptiveTrendTradingStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicAdaptiveTrendTradingStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
