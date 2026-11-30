import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_moving_average_crossover_intraday_futures_trading_strategy import (
    DualMovingAverageCrossoverIntradayFuturesTradingStrategy,
    DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig,
)
from strategies.dual_moving_average_crossover_intraday_futures_trading_strategy.strategy import (
    _PineWma,
    _cross_direction,
    _session_allows_entry,
)


def _timestamp(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    value = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    return int(value.timestamp() * 1_000_000_000)


def _bar(bar_type: BarType, close: float, ts_event: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts_event,
        ts_init=ts_event,
    )


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        config = DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_wma_period=5,
            slow_wma_period=20,
            trend_wma_period=50,
            session_start_hour=9,
            session_start_minute=0,
            session_end_hour=14,
            session_end_minute=30,
            warmup_days=3,
        )
        strategy = DualMovingAverageCrossoverIntradayFuturesTradingStrategy(config)
        self.assertEqual(int(strategy.config.fast_wma_period), 5)
        self.assertEqual(int(strategy.config.slow_wma_period), 20)
        self.assertEqual(int(strategy.config.trend_wma_period), 50)

    def test_cross_direction_matches_pine_cross_functions(self) -> None:
        self.assertEqual(_cross_direction(9.0, 10.0, 11.0, 10.0), 1)
        self.assertEqual(_cross_direction(11.0, 10.0, 9.0, 10.0), -1)
        self.assertEqual(_cross_direction(11.0, 10.0, 12.0, 10.0), 0)

    def test_pine_wma_weights_newest_value_most(self) -> None:
        indicator = _PineWma(3)
        for value in (1.0, 2.0, 3.0):
            indicator.update_raw(value)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value, 14.0 / 6.0)

    def test_advance_emits_source_long_then_short_direction(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            fast_wma_period=2,
            slow_wma_period=3,
            trend_wma_period=4,
        )
        strategy = DualMovingAverageCrossoverIntradayFuturesTradingStrategy(config)
        signals = []
        for offset, close in enumerate((4.0, 3.0, 2.0, 1.0, 10.0, 0.0)):
            signals.append(
                strategy._advance(
                    _bar(bar_type, close, _timestamp(2026, 8, 19, 9 + offset)),
                ),
            )
        self.assertEqual(signals[-2:], [1, -1])

    def test_session_uses_weekdays_and_excludes_end_boundary(self) -> None:
        self.assertTrue(_session_allows_entry(_timestamp(2026, 8, 19, 9), 9, 0, 14, 30))
        self.assertTrue(
            _session_allows_entry(_timestamp(2026, 8, 19, 14, 29), 9, 0, 14, 30),
        )
        self.assertFalse(
            _session_allows_entry(_timestamp(2026, 8, 19, 14, 30), 9, 0, 14, 30),
        )
        self.assertFalse(
            _session_allows_entry(_timestamp(2026, 8, 22, 10), 9, 0, 14, 30),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        strategy = DualMovingAverageCrossoverIntradayFuturesTradingStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertIsInstance(strategy, DualMovingAverageCrossoverIntradayFuturesTradingStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_crossover_intraday_futures_trading_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossoverIntradayFuturesTradingStrategy
V3_CONFIG = strategy_module.DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-crossover-intraday-futures-trading-strategy"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"fast_wma_period": 30}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _signal_stub(*, long=False, short=False, pending=False, signal=0,
                 avg_px_open=100.0, records=True):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "records": records}

    def positions_open(**kw):
        if not (state["long"] or state["short"]):
            return []
        return [SimpleNamespace(avg_px_open=avg_px_open)] if state["records"] else []

    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=V3_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=positions_open),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: signal,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_stop_hit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _mbar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _signal_stub(short=True, signal=1)
    V3_CLASS.on_bar(stub, _mbar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, state = _signal_stub(short=True, signal=1)
    V3_CLASS.on_bar(stub, _mbar(102.0, 98.0, 101.0))
    state["short"] = False
    state["pending"] = True
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub, calls, state = _signal_stub(short=True, signal=1)
    V3_CLASS.on_bar(stub, _mbar(102.0, 98.0, 101.0))
    state["short"] = False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_v3_flat_account_enters_and_same_side_does_not_add():
    stub, calls, _ = _signal_stub(signal=-1)
    V3_CLASS.on_bar(stub, _mbar(102.0, 98.0, 101.0))
    assert calls == [("enter", OrderSide.SELL, 101.0)]
    stub, calls, _ = _signal_stub(long=True, signal=1)
    V3_CLASS.on_bar(stub, _mbar(102.0, 98.0, 101.0))
    assert calls == []


def test_v3_long_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _signal_stub(long=True, signal=-1, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _mbar(101.0, 95.01, 96.0))
    # 95.01 is above the 5% stop: plain reversal close with a deferred entry, no cancel.
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._deferred_entry is not None
    stub, calls, state = _signal_stub(long=True, signal=-1, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _mbar(101.0, 95.0, 96.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _mbar(101.0, 95.0, 96.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _mbar(101.0, 95.0, 96.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 96.0)


def test_v3_short_stop_without_signal_and_unrecorded_position_close():
    stub, calls, _ = _signal_stub(short=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _mbar(104.99, 99.0, 104.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _mbar(105.0, 99.0, 104.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True, records=False)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


if __name__ == "__main__":
    unittest.main()
