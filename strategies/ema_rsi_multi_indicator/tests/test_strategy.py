from __future__ import annotations

import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_rsi_multi_indicator import __all__
from strategies.ema_rsi_multi_indicator.strategy import PineEma
from strategies.ema_rsi_multi_indicator.strategy import PineRsi
from strategies.ema_rsi_multi_indicator.strategy import signal_side


class SourceIndicatorTest(unittest.TestCase):
    def test_ema_is_seeded_from_first_close(self) -> None:
        indicator = PineEma(3)
        self.assertEqual(indicator.update(10.0), 10.0)
        self.assertEqual(indicator.update(14.0), 12.0)

    def test_rsi_uses_wilder_seed_and_source_period(self) -> None:
        indicator = PineRsi(3)
        for close in (10.0, 11.0, 12.0):
            indicator.update(close)
            self.assertFalse(indicator.initialized)
        indicator.update(13.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 100.0)


class SourceSignalTest(unittest.TestCase):
    def test_long_requires_cross_rsi_and_long_term_ema_filters(self) -> None:
        values = {
            "previous_short_ema": 99.0,
            "previous_medium_ema": 100.0,
            "short_ema": 101.0,
            "medium_ema": 100.0,
            "long_term_ema": 98.0,
            "rsi": 69.0,
            "close": 102.0,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertEqual(signal_side(**values), 1)
        self.assertEqual(signal_side(**(values | {"rsi": 70.0})), 0)
        self.assertEqual(signal_side(**(values | {"close": 98.0})), 0)

    def test_short_requires_cross_rsi_and_long_term_ema_filters(self) -> None:
        values = {
            "previous_short_ema": 101.0,
            "previous_medium_ema": 100.0,
            "short_ema": 99.0,
            "medium_ema": 100.0,
            "long_term_ema": 102.0,
            "rsi": 31.0,
            "close": 98.0,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertEqual(signal_side(**values), -1)
        self.assertEqual(signal_side(**(values | {"rsi": 30.0})), 0)
        self.assertEqual(signal_side(**(values | {"close": 102.0})), 0)

    def test_equal_previous_values_can_start_a_cross(self) -> None:
        self.assertEqual(
            signal_side(
                previous_short_ema=100.0,
                previous_medium_ema=100.0,
                short_ema=101.0,
                medium_ema=100.0,
                long_term_ema=99.0,
                rsi=50.0,
                close=102.0,
                overbought=70.0,
                oversold=30.0,
            ),
            1,
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = __import__("strategies.ema_rsi_multi_indicator", fromlist=["__all__"])
        exported = [getattr(package, name) for name in __all__]
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "ema_rsi_multi_indicator",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        package = __import__("strategies.ema_rsi_multi_indicator", fromlist=[__all__[1]])
        self.assertIs(resolved.strategy_cls, getattr(package, __all__[1]))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_multi_indicator import strategy as strategy_module
from strategies.ema_rsi_multi_indicator.strategy import EmaRsiMultiIndicatorConfig
from strategies.ema_rsi_multi_indicator.strategy import EmaRsiMultiIndicatorStrategy

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


class _Qty(float):
    def as_double(self) -> float:
        return float(self)


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                           make_qty=lambda raw, round_down: _Qty(int(raw * 100) / 100))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
                           instrument=_instrument())


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaRsiMultiIndicatorStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.0639 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-rsi-multi-indicator"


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


def _position(qty, avg=100.0, long=True):
    return SimpleNamespace(quantity=_Qty(qty), avg_px_open=avg, is_long=long, is_short=not long)


def _bar_stub(target=0):
    calls = []
    state = {"positions": [], "pending": False}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}
    stub = SimpleNamespace(
        id="S-1", instrument=_instrument(), config=SimpleNamespace(**cfg),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_reversal=None,
        _process_bar=lambda bar, allow_orders: target,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _quantity=lambda price: _Qty(1.0),
        submit_order=lambda order: calls.append(("submit", order.side, order.quantity)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side, quantity=float(quantity))),
    )
    for name in ("_position", "_current_side", "_stop_hit", "_latch_exit",
                 "_submit_market_target", "_try_pending_reversal", "_enter",
                 "on_position_closed", "on_order_canceled"):
        setattr(stub, name, MethodType(getattr(EmaRsiMultiIndicatorStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=10,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_opens_one_sized_order():
    stub, calls, _ = _bar_stub(target=-1)
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("submit", OrderSide.SELL, 1.0)]


def test_same_side_signal_does_not_pyramid():
    stub, calls, state = _bar_stub(target=1)
    state["positions"] = [_position(1.0, long=True)]
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _bar_stub(target=-1)
    state["positions"] = [_position(1.0, long=True)]
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_reversal == (-1, 100.0)
    calls.clear()
    # Old side still open: no opening.
    stub.on_position_closed(None)
    assert calls == []
    state["positions"] = []
    state["pending"] = True
    stub.on_order_canceled(None)
    assert calls == []
    state["pending"] = False
    stub.on_position_closed(None)
    assert calls == [("submit", OrderSide.SELL, 1.0)]
    assert stub._pending_reversal is None


def test_stale_reversal_dropped_on_next_bar():
    stub, calls, state = _bar_stub(target=0)
    stub._pending_reversal = (1, 100.0)
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._pending_reversal is None and calls == []


@pytest.mark.parametrize("long,bar_ok,bar_hit", [
    (True, (101.0, 92.01, 95.0), (101.0, 92.0, 95.0)),
    (False, (107.99, 99.0, 105.0), (108.0, 99.0, 105.0)),
])
def test_stop_loss_cancels_and_closes_reduce_only_then_latches(long, bar_ok, bar_hit):
    stub, calls, state = _bar_stub(target=0)
    state["positions"] = [_position(5.0, avg=100.0, long=long)]
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(*bar_ok))
    assert calls == []
    stub._process_bar = lambda bar, allow_orders: -1 if long else 1
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(*bar_hit))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_reversal is None
    calls.clear()
    state["positions"] = []
    state["pending"] = True
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(*bar_hit))
    stub.on_position_closed(None)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(*bar_hit))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "submit"]


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    fresh = EmaRsiMultiIndicatorStrategy(_config())
    stub, calls, state = _bar_stub(target=0)
    stub._exit_pending = fresh._exit_pending
    stub._pending_reversal = fresh._pending_reversal
    state["positions"] = [_position(5.0, avg=100.0, long=False)]
    EmaRsiMultiIndicatorStrategy.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaRsiMultiIndicatorConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.1},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaRsiMultiIndicatorStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaRsiMultiIndicatorStrategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    for venue in preset["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    # Legacy 1.0 BTC at the 63,924.6 median close over 2026-05-22..2026-08-20.
    assert c.order_fraction == pytest.approx(63924.6 / (100000.0 * 10.0), abs=1e-4)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["benchmark_directionality"] == "long_short" and profile["shorting_supported"]
