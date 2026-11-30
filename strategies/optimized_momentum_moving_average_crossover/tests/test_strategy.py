from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.optimized_momentum_moving_average_crossover.strategy import (
    OptimizedMomentumMovingAverageCrossoverConfig,
)
from strategies.optimized_momentum_moving_average_crossover.strategy import RollingSMA
from strategies.optimized_momentum_moving_average_crossover.strategy import SignalDirection
from strategies.optimized_momentum_moving_average_crossover.strategy import crossover_signal


class OptimizedMomentumMovingAverageCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = OptimizedMomentumMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_period=10,
            slow_period=20,
            risk_percentage=1.0,
            risk_per_trade=2.0,
            warmup_days=2,
        )

        self.assertEqual(config.fast_period, 10)
        self.assertEqual(config.slow_period, 20)
        self.assertEqual(config.risk_percentage, 1.0)
        self.assertEqual(config.risk_per_trade, 2.0)

    def test_rolling_sma_uses_only_its_fixed_window(self) -> None:
        average = RollingSMA(3)
        for close in (1.0, 2.0, 3.0):
            average.update(close)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)

        average.update(6.0)
        self.assertEqual(average.value, 11.0 / 3.0)

    def test_crossover_signal_preserves_pine_cross_semantics(self) -> None:
        self.assertIs(crossover_signal(10.0, 10.0, 11.0, 10.0), SignalDirection.LONG)
        self.assertIs(crossover_signal(10.0, 10.0, 9.0, 10.0), SignalDirection.SHORT)
        self.assertIsNone(crossover_signal(11.0, 10.0, 12.0, 10.0))
        self.assertIsNone(crossover_signal(9.0, 10.0, 8.0, 10.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = OptimizedMomentumMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            risk_percentage=strategy["risk_percentage"],
            risk_per_trade=strategy["risk_per_trade"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 12, config.slow_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.optimized_momentum_moving_average_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.OptimizedMomentumMovingAverageCrossover
CfgCls = strategy_module.OptimizedMomentumMovingAverageCrossoverConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=1.2))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=1.2, max_equivalent_leverage=1.2))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.639246 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 1.2 * 0.639246 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "optimized-momentum-moving-average-crossover"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"fast_period": 20}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy fixed 1 BTC at the BTCUSDT 2026-05-22..2026-08-20 median daily close 63924.6 USDT with venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(63924.6)
    assert notional >= 100.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 92.0, 8.0)
    assert not hit(1, 100.0, 101.0, 92.01, 8.0)
    assert hit(-1, 100.0, 108.0, 99.0, 8.0)
    assert not hit(-1, 100.0, 107.99, 99.0, 8.0)
    assert hit(1, None, 101.0, 99.0, 8.0)  # no average entry fails closed
    assert not hit(0, None, 101.0, 99.0, 8.0)


def _flip_stub(*, flat=True, pending=False, positions=None, **extra):
    calls = []
    st = {"flat": flat, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, **extra}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    stub._has_pending_orders = stub._has_pending
    for name in ("_latch_exit", "_stop_required", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low, close=None):
    close = low if close is None else close
    return SimpleNamespace(
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def test_latch_exit_closes_reduce_only_until_flat_without_entry():
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._latch_exit()
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._latch_exit()
    assert stub._exit_pending is True
    st["pending"] = False
    stub._latch_exit()
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None  # old side still open: no opening
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st.update(flat=True, pending=True)
    stub.on_position_closed(event)
    assert calls == []
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["pending"] = False
    stub._exit_pending = True
    stub.on_position_closed(event)
    assert calls == []  # a latched risk exit never re-opens
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub._exit_pending = False
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, _, st = _flip_stub(flat=False)
    pct = stub.config.stop_loss_pct
    assert stub._stop_required(_bar(101.0, 99.0), 1)  # no position record: fail closed
    st["positions"] = [SimpleNamespace(avg_px_open=200.0)]
    assert not stub._stop_required(_bar(201.0, 200.0 * (100.0 - pct) / 100.0 + 0.01), 1)
    assert stub._stop_required(_bar(201.0, 200.0 * (100.0 - pct) / 100.0), 1)
    assert stub._stop_required(_bar(200.0 * (100.0 + pct) / 100.0, 199.0), -1)


def _cross_stub(*, long=False, short=False, pending=False, avg=100.0):
    stub, calls, st = _flip_stub(flat=not (long or short), pending=pending,
                                 positions=[SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
    stub.portfolio.is_net_long = lambda i: long
    stub.portfolio.is_net_short = lambda i: short
    stub.previous_fast = stub.previous_slow = 0.0
    stub._update_averages = lambda close: None
    stub.fast_sma = stub.slow_sma = SimpleNamespace(value=0.0)
    stub._enter_or_reverse = MethodType(Cls._enter_or_reverse, stub)
    bar = _bar(101.0, 99.0, 100.0)
    bar.bar_type = stub.config.bar_type
    return stub, calls, bar


def test_reversal_closes_first_and_defers_the_new_side(monkeypatch):
    monkeypatch.setattr(strategy_module, "crossover_signal", lambda *a: strategy_module.SignalDirection.SHORT)
    stub, calls, bar = _cross_stub(long=True)
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)


def test_flat_cross_enters_once_and_aligned_or_pending_does_not(monkeypatch):
    monkeypatch.setattr(strategy_module, "crossover_signal", lambda *a: strategy_module.SignalDirection.LONG)
    stub, calls, bar = _cross_stub()
    Cls.on_bar(stub, bar)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, bar = _cross_stub(long=True)
    Cls.on_bar(stub, bar)
    assert calls == []
    stub, calls, bar = _cross_stub(pending=True)
    Cls.on_bar(stub, bar)
    assert calls == []


def test_stop_touch_latches_reduce_only_exit_and_skips_signal(monkeypatch):
    monkeypatch.setattr(strategy_module, "crossover_signal", lambda *a: strategy_module.SignalDirection.SHORT)
    stub, calls, _ = _cross_stub(short=True, avg=100.0)
    bar = _bar(105.0, 99.0, 104.0)
    bar.bar_type = stub.config.bar_type
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
