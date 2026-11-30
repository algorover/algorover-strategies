from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

import unittest
from datetime import datetime
from datetime import timezone
from unittest.mock import MagicMock
from unittest.mock import patch

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus
from nautilus_trader.common.component import TestClock
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import PositionId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.position import Position
from nautilus_trader.portfolio.portfolio import Portfolio
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.test_kit.stubs.events import TestEventStubs
from nautilus_trader.test_kit.stubs.execution import TestExecStubs
from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs

from strategies.kama_trend import strategy as strategy_module
from strategies.kama_trend.strategy import KamaTrend
from strategies.kama_trend.strategy import KamaTrendConfig
from strategies.kama_trend.strategy import decide_bar_action
from strategies.kama_trend.strategy import exit_signal
from strategies.kama_trend.strategy import kama_slope_pct
from strategies.kama_trend.strategy import risk_exit
from strategies.kama_trend.strategy import trend_signal


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
TEST_INSTRUMENT = TestInstrumentProvider.btcusdt_perp_binance()


def make_config(**overrides) -> KamaTrendConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "period_er": 5,
        "period_alpha_fast": 2,
        "period_alpha_slow": 10,
        "slope_lookback_bars": 2,
        "min_slope_pct": 0.10,
        "stop_loss_pct": 3.0,
        "take_profit_pct": 6.0,
        "max_hold_bars": 48,
        "cooldown_bars": 2,
        "initial_capital": 10_000,
        "leverage": 1,
        "order_fraction": 0.3,
        "max_equivalent_leverage": 2,
        "max_total_exposure_fraction": 1,
        "warmup_days": 5,
    }
    values.update(overrides)
    return KamaTrendConfig(**values)


def _wired_strategy(config: KamaTrendConfig | None = None):
    """Register a strategy against real Cache/Portfolio/MessageBus/Clock components."""
    clock = TestClock()
    msgbus = MessageBus(trader_id=TestIdStubs.trader_id(), clock=clock)
    cache = Cache(database=None)
    cache.add_instrument(TEST_INSTRUMENT)
    portfolio = Portfolio(msgbus=msgbus, cache=cache, clock=clock)
    strategy = KamaTrend(config or make_config())
    strategy.register(
        trader_id=TestIdStubs.trader_id(),
        portfolio=portfolio,
        msgbus=msgbus,
        cache=cache,
        clock=clock,
    )
    strategy.instrument = TEST_INSTRUMENT  # bypass on_start (no DataEngine in unit tests)
    return strategy, cache, portfolio


def _make_bar(close: float, *, hour: int, day: int = 1) -> Bar:
    ts = int(datetime(2026, 8, day, hour % 24, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    # Advance day when hour wraps to keep timestamps unique and increasing.
    if hour >= 24:
        day = day + hour // 24
        hour = hour % 24
        ts = int(datetime(2026, 8, day, hour, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _add_open_order(cache: Cache, strategy: KamaTrend, client_order_id: str) -> None:
    order = TestExecStubs.make_accepted_order(
        instrument=TEST_INSTRUMENT,
        order_side=OrderSide.BUY,
        quantity=TEST_INSTRUMENT.make_qty(1),
        price=TEST_INSTRUMENT.make_price(100),
        strategy_id=strategy.id,
        client_order_id=ClientOrderId(client_order_id),
    )
    cache.add_order(order)
    cache.update_order(order)


def _seed_long_position(cache: Cache, portfolio: Portfolio, strategy: KamaTrend) -> None:
    order = TestExecStubs.limit_order(
        instrument=TEST_INSTRUMENT,
        order_side=OrderSide.BUY,
        quantity=TEST_INSTRUMENT.make_qty(1),
        price=TEST_INSTRUMENT.make_price(100),
        strategy_id=strategy.id,
        client_order_id=ClientOrderId("O-LONG-1"),
    )
    order.apply(TestEventStubs.order_submitted(order=order))
    order.apply(TestEventStubs.order_accepted(order=order))
    fill = TestEventStubs.order_filled(
        order=order,
        instrument=TEST_INSTRUMENT,
        strategy_id=strategy.id,
        position_id=PositionId("P-LONG-1"),
        last_px=TEST_INSTRUMENT.make_price(100),
    )
    order.apply(fill)
    position = Position(instrument=TEST_INSTRUMENT, fill=fill)
    cache.add_position(position, OmsType.NETTING)
    portfolio.update_position(TestEventStubs.position_opened(position))


class KamaTrendTests(unittest.TestCase):
    def test_default_config_constructs_strategy(self) -> None:
        strategy = KamaTrend(make_config())
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(strategy.config.period_er, 5)
        self.assertEqual(strategy.config.slope_lookback_bars, 2)
        self.assertTrue(strategy.config.allow_long)
        self.assertTrue(strategy.config.allow_short)

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KamaTrend(make_config(period_alpha_fast=10, period_alpha_slow=10))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(period_alpha_fast=20, period_alpha_slow=10))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(order_fraction=1.5))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(max_total_exposure_fraction=1.5))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(stop_loss_pct=0.05))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(allow_long=False, allow_short=False))
        with self.assertRaises(ValueError):
            KamaTrend(make_config(warmup_days=1, period_er=100, period_alpha_slow=100))

    def test_kama_slope_pct(self) -> None:
        self.assertAlmostEqual(kama_slope_pct(101.5, 100.0), 1.5)
        self.assertAlmostEqual(kama_slope_pct(98.0, 100.0), -2.0)
        with self.assertRaises(ValueError):
            kama_slope_pct(100.0, 0.0)

    def test_trend_signal_requires_slope_and_price_agreement(self) -> None:
        self.assertIsNone(
            trend_signal(
                close=101.0,
                kama=100.0,
                slope_pct=0.05,
                min_slope_pct=0.10,
                allow_long=True,
                allow_short=True,
            ),
        )
        self.assertEqual(
            trend_signal(
                close=101.0,
                kama=100.0,
                slope_pct=0.20,
                min_slope_pct=0.10,
                allow_long=True,
                allow_short=True,
            ),
            "LONG",
        )
        self.assertEqual(
            trend_signal(
                close=99.0,
                kama=100.0,
                slope_pct=-0.20,
                min_slope_pct=0.10,
                allow_long=True,
                allow_short=True,
            ),
            "SHORT",
        )
        self.assertIsNone(
            trend_signal(
                close=99.0,
                kama=100.0,
                slope_pct=-0.20,
                min_slope_pct=0.10,
                allow_long=True,
                allow_short=False,
            ),
        )
        self.assertIsNone(
            trend_signal(
                close=101.0,
                kama=100.0,
                slope_pct=-0.20,
                min_slope_pct=0.10,
                allow_long=True,
                allow_short=True,
            ),
        )

    def test_exit_signal_on_cross_or_slope_reversal(self) -> None:
        self.assertTrue(exit_signal(close=99.0, kama=100.0, slope_pct=0.2, is_long=True))
        self.assertTrue(exit_signal(close=101.0, kama=100.0, slope_pct=-0.1, is_long=True))
        self.assertFalse(exit_signal(close=101.0, kama=100.0, slope_pct=0.2, is_long=True))
        self.assertTrue(exit_signal(close=101.0, kama=100.0, slope_pct=-0.2, is_long=False))
        self.assertTrue(exit_signal(close=99.0, kama=100.0, slope_pct=0.1, is_long=False))
        self.assertFalse(exit_signal(close=99.0, kama=100.0, slope_pct=-0.2, is_long=False))

    def test_risk_exit_covers_stop_target_and_max_hold(self) -> None:
        self.assertTrue(
            risk_exit(
                close=96.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=1,
                max_hold_bars=48,
            ),
        )
        self.assertTrue(
            risk_exit(
                close=107.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=1,
                max_hold_bars=48,
            ),
        )
        self.assertTrue(
            risk_exit(
                close=100.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=48,
                max_hold_bars=48,
            ),
        )
        self.assertFalse(
            risk_exit(
                close=101.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=5,
                max_hold_bars=48,
            ),
        )

    def test_decide_bar_action_cooldown_blocks_entry(self) -> None:
        self.assertIsNone(
            decide_bar_action(
                close=101.0,
                kama=100.0,
                slope_pct=0.5,
                is_long=False,
                is_short=False,
                min_slope_pct=0.1,
                allow_long=True,
                allow_short=True,
                entry=0.0,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=0,
                max_hold_bars=48,
                cooldown_remaining=2,
            ),
        )
        self.assertEqual(
            decide_bar_action(
                close=101.0,
                kama=100.0,
                slope_pct=0.5,
                is_long=False,
                is_short=False,
                min_slope_pct=0.1,
                allow_long=True,
                allow_short=True,
                entry=0.0,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=0,
                max_hold_bars=48,
                cooldown_remaining=0,
            ),
            "enter_long",
        )

    def test_decide_bar_action_exit_on_slope_reversal(self) -> None:
        self.assertEqual(
            decide_bar_action(
                close=101.0,
                kama=100.0,
                slope_pct=-0.1,
                is_long=True,
                is_short=False,
                min_slope_pct=0.1,
                allow_long=True,
                allow_short=True,
                entry=100.0,
                stop_loss_pct=3.0,
                take_profit_pct=6.0,
                hold_bars=3,
                max_hold_bars=48,
                cooldown_remaining=0,
            ),
            "exit",
        )

    def test_position_quantity_uses_managed_capital_and_leverage(self) -> None:
        strategy, _cache, _portfolio = _wired_strategy(
            make_config(initial_capital=10_000, leverage=2, order_fraction=0.3),
        )

        snapshot = SimpleNamespace(
            current_equity=10_000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        with patch(
            "strategies.kama_trend.strategy.account_exposure_snapshot",
            return_value=snapshot,
        ):
            quantity = strategy._position_quantity(50_000)

        self.assertIsNotNone(quantity)
        self.assertAlmostEqual(float(quantity), 0.12)

    def test_on_bar_open_order_guard_blocks_entry(self) -> None:
        strategy, cache, _portfolio = _wired_strategy()
        enter = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]
        _add_open_order(cache, strategy, "O-GUARD-1")
        self.assertTrue(
            cache.orders_open(instrument_id=INSTRUMENT, strategy_id=strategy.id),
        )

        # Strong uptrend: enough bars to warm KAMA and slope history.
        for hour in range(20):
            strategy.on_bar(_make_bar(100.0 + hour * 0.5, hour=hour))

        enter.assert_not_called()

    def test_on_bar_flat_trend_ready_enters_long(self) -> None:
        strategy, _cache, _portfolio = _wired_strategy()
        enter = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]

        for hour in range(20):
            strategy.on_bar(_make_bar(100.0 + hour * 0.8, hour=hour))

        enter.assert_called()
        first_side, first_price = enter.call_args_list[0].args
        self.assertEqual(first_side, OrderSide.BUY)
        self.assertGreater(first_price, 100.0)

    def test_on_bar_exit_when_long_on_kama_cross(self) -> None:
        strategy, cache, portfolio = _wired_strategy()
        enter = MagicMock()
        close_all = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]
        strategy.close_all_positions = close_all  # type: ignore[method-assign]

        # Warm KAMA on an uptrend first, then seed a long and dump price.
        for hour in range(12):
            strategy.on_bar(_make_bar(100.0 + hour * 0.5, hour=hour))
        _seed_long_position(cache, portfolio, strategy)
        self.assertTrue(portfolio.is_net_long(INSTRUMENT))
        strategy._entry_reference = 100.0

        strategy.on_bar(_make_bar(90.0, hour=12))
        close_all.assert_called_with(INSTRUMENT, reduce_only=True)



PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KamaTrend
CONFIG = KamaTrendConfig
SIZER_NAME = "_position_quantity"
SLUG = "kama-trend"
OLD_FRACTION = 0.3


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(OLD_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _latch_stub(*, in_position, pending=False, avg=100.0, entry_reference=0.0):
    calls = []
    state = {"pos": in_position, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": "I"}),
        kama=SimpleNamespace(initialized=False), _kama_history=[],
        _update_indicators=lambda bar: None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["pos"], is_net_short=lambda i: False),
        _average_entry_price=lambda: avg if state["pos"] else None,
        _entry_reference=entry_reference, _exit_pending=False,
        _cooldown_remaining=0, _hold_bars=0,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter",)),
    )
    stub._latch_exit = MethodType(CLASS._latch_exit, stub)
    return stub, calls, state


BAR = SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: 100.0))


def test_exit_latch_keeps_closing_reduce_only_until_flat_without_pending():
    stub, calls, state = _latch_stub(in_position=True)
    stub._exit_pending = True
    CLASS.on_bar(stub, BAR)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state["pos"] = False
    state["pending"] = True
    CLASS.on_bar(stub, BAR)
    assert calls[-1] == ("cancel",) and stub._exit_pending
    state["pending"] = False
    CLASS.on_bar(stub, BAR)
    assert not stub._exit_pending and ("enter",) not in calls


def test_restart_position_without_entry_price_is_closed_through_latch():
    stub, calls, _ = _latch_stub(in_position=True, avg=None)
    stub._average_entry_price = lambda: None
    CLASS.on_bar(stub, BAR)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._cooldown_remaining == stub.config.cooldown_bars


def test_known_entry_price_does_not_force_exit():
    stub, calls, _ = _latch_stub(in_position=True, avg=100.0)
    CLASS.on_bar(stub, BAR)
    assert calls == [] and not stub._exit_pending


def test_demo_preset_uses_managed_fields():
    demo = json.loads((PACKAGE / "configs/demo_1m.json").read_text())
    config = CONFIG.parse(json.dumps(demo["strategy"]))
    assert "notional_fraction" not in demo["strategy"]
    assert config.order_fraction <= config.max_total_exposure_fraction
    assert demo["backtest"]["venues"]["BINANCE"]["default_leverage"] == config.leverage


if __name__ == "__main__":
    unittest.main()
