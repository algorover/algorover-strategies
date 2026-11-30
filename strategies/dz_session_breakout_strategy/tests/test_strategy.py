from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import ast

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dz_session_breakout_strategy import __all__
from strategies.dz_session_breakout_strategy import strategy as strategy_module
from strategies.dz_session_breakout_strategy.strategy import DZSessionBreakoutSignal
from strategies.dz_session_breakout_strategy.strategy import DZSessionBreakoutStrategy
from strategies.dz_session_breakout_strategy.strategy import DZSessionBreakoutStrategyConfig


class DZSessionBreakoutSignalTest(unittest.TestCase):
    def _seed(self, signal: DZSessionBreakoutSignal) -> datetime:
        start = datetime(2026, 5, 14, 0, tzinfo=timezone.utc)
        for index in range(10):
            signal.update(
                start + timedelta(hours=index),
                100.0 + index,
                90.0 + index,
            )
        return start

    def test_short_uses_breakout_above_high_and_new_lower_low(self) -> None:
        signal = DZSessionBreakoutSignal()
        start = self._seed(signal)
        result = signal.update(
            start + timedelta(days=1, hours=13),
            110.0,
            80.0,
        )
        self.assertEqual(result, "SHORT")

    def test_long_preserves_low_vs_high_expression_and_new_higher_high(self) -> None:
        signal = DZSessionBreakoutSignal()
        start = self._seed(signal)
        result = signal.update(
            start + timedelta(days=1, hours=14),
            120.0,
            100.0,
        )
        self.assertEqual(result, "LONG")

    def test_source_time_expression_ignores_open_minute(self) -> None:
        signal = DZSessionBreakoutSignal(london_open_minute=30)
        start = self._seed(signal)
        result = signal.update(
            start + timedelta(days=1, hours=13, minutes=1),
            110.0,
            80.0,
        )
        self.assertEqual(result, "SHORT")

    def test_close_hour_allows_only_minute_zero(self) -> None:
        signal = DZSessionBreakoutSignal()
        start = self._seed(signal)
        self.assertIsNone(signal.update(
            start + timedelta(days=1, hours=16, minutes=1),
            110.0,
            80.0,
        ))

    def test_rejects_invalid_and_unordered_bars(self) -> None:
        signal = DZSessionBreakoutSignal()
        now = datetime(2026, 5, 14, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "high"):
            signal.update(now, 90.0, 100.0)
        signal.update(now, 100.0, 90.0)
        with self.assertRaisesRegex(ValueError, "ordered"):
            signal.update(now, 101.0, 91.0)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.dz_session_breakout_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_and_marketplace_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "dz_session_breakout_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "DZSessionBreakoutStrategy")
        self.assertEqual(resolved.config_cls.__name__, "DZSessionBreakoutStrategyConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")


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
        result = DZSessionBreakoutStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=20.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 10.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 20.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dz-session-breakout-strategy"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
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


def _bar_stub(*, long=False, short=False, pending=False, direction=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        signal=SimpleNamespace(update=lambda t, h, l: direction),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_position_side", "_process_bar"):
        setattr(stub, name, MethodType(getattr(DZSessionBreakoutStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=1_700_000_000_000_000_000,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, direction="LONG")
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    DZSessionBreakoutStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, direction="LONG")
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DZSessionBreakoutStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, direction="LONG")
    DZSessionBreakoutStrategy.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    DZSessionBreakoutStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_same_side_is_ignored():
    stub, calls, _ = _bar_stub(direction="SHORT")
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(short=True, direction="SHORT")
    DZSessionBreakoutStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_long_stop_boundary_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, direction="SHORT", avg_px_open=100.0)
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is not None
    stub, calls, _ = _bar_stub(long=True, direction="SHORT", avg_px_open=100.0)
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, direction="LONG")
    stub._exit_pending = True
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    DZSessionBreakoutStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DZSessionBreakoutStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"leverage": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DZSessionBreakoutStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DZSessionBreakoutStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source fixed 1 SOL at the 2026-05-22..2026-08-20 median SOLUSDT close 75.065.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(75.065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
