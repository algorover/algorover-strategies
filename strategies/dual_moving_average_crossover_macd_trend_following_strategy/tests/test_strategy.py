from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_moving_average_crossover_macd_trend_following_strategy as strategy_package
from strategies.dual_moving_average_crossover_macd_trend_following_strategy.strategy import (
    DualMovingAverageCrossoverMacdTrendFollowingConfig,
)
from strategies.dual_moving_average_crossover_macd_trend_following_strategy.strategy import (
    _SimpleMovingAverage,
)
from strategies.dual_moving_average_crossover_macd_trend_following_strategy.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_only_uses_green_for_entry_and_red_for_exit(self) -> None:
        self.assertEqual(fmz_signal(0.5, 0.2, "FLAT", "Long only"), "ENTER_LONG")
        self.assertEqual(fmz_signal(-0.5, -0.2, "LONG", "Long only"), "EXIT")
        self.assertIsNone(fmz_signal(0.1, 0.2, "LONG", "Long only"))
        self.assertIsNone(fmz_signal(-0.1, -0.2, "LONG", "Long only"))

    def test_short_only_uses_red_for_entry_and_green_for_exit(self) -> None:
        self.assertEqual(fmz_signal(-0.5, -0.2, "FLAT", "Short only"), "ENTER_SHORT")
        self.assertEqual(fmz_signal(0.5, 0.2, "SHORT", "Short only"), "EXIT")
        self.assertIsNone(fmz_signal(-0.1, -0.2, "FLAT", "Short only"))

    def test_both_mode_reverses_only_on_zero_filtered_states(self) -> None:
        self.assertEqual(fmz_signal(0.5, 0.2, "SHORT", "Both"), "REVERSE_LONG")
        self.assertEqual(fmz_signal(-0.5, -0.2, "LONG", "Both"), "REVERSE_SHORT")
        self.assertIsNone(fmz_signal(0.1, 0.2, "SHORT", "Both"))

    def test_simple_average_initializes_after_full_period(self) -> None:
        average = _SimpleMovingAverage(3)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertFalse(average.initialized)
        average.update_raw(6.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageCrossoverMacdTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            direction_mode="Long only",
            fast_length=12,
            slow_length=26,
            source_type="close",
            signal_length=9,
            sma_source=False,
            sma_signal=False,
            warmup_days=40,
        )
        self.assertEqual(
            (
                config.direction_mode,
                config.fast_length,
                config.slow_length,
                config.source_type,
                config.signal_length,
                config.sma_source,
                config.sma_signal,
            ),
            ("Long only", 12, 26, "close", 9, False, False),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMovingAverageCrossoverMacdTrendFollowingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_macd_trend_following_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "DualMovingAverageCrossoverMacdTrendFollowing",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "DualMovingAverageCrossoverMacdTrendFollowingConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "DualMovingAverageCrossoverMacdTrendFollowing",
                "DualMovingAverageCrossoverMacdTrendFollowingConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "dual-moving-average-crossover-macd-trend-following-strategy",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_crossover_macd_trend_following_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossoverMacdTrendFollowing
V3_CONFIG = strategy_module.DualMovingAverageCrossoverMacdTrendFollowingConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-crossover-macd-trend-following-strategy"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"direction_mode": "Sideways"}])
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

V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _signal_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, records=True,
                 mode="Both"):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "records": records}

    def positions_open(**kw):
        if not (state["long"] or state["short"]):
            return []
        return [SimpleNamespace(avg_px_open=avg_px_open)] if state["records"] else []

    average = SimpleNamespace(update_raw=lambda v: None, initialized=True, value=0.0)
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0,
                               direction_mode=mode),
        fast_ma=average, slow_ma=average, signal_ma=average, macd=0.0,
        _source_value=lambda bar: 1.0,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=positions_open),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_stop_hit", "_is_flat", "_position"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar, action=None):
    with patch.object(strategy_module, "fmz_signal", return_value=action):
        V3_CLASS._process_bar(stub, bar, trade=True)


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _signal_stub(short=True)
    _run(stub, _bar(102.0, 98.0, 101.0), "REVERSE_LONG")
    assert calls == [("close", V3_INSTRUMENT, True)]
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, state = _signal_stub(short=True)
    _run(stub, _bar(102.0, 98.0, 101.0), "REVERSE_LONG")
    state["short"] = False
    state["pending"] = True
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub, calls, state = _signal_stub(short=True)
    _run(stub, _bar(102.0, 98.0, 101.0), "REVERSE_LONG")
    state["short"] = False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_v3_source_exit_and_flat_entry():
    stub, calls, _ = _signal_stub(long=True, mode="Long only")
    _run(stub, _bar(102.0, 98.0, 101.0), "EXIT")
    assert calls == [("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(mode="Long only")
    _run(stub, _bar(102.0, 98.0, 101.0), "ENTER_LONG")
    assert calls == [("enter", OrderSide.BUY, 101.0)]


def test_v3_long_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _signal_stub(long=True, avg_px_open=100.0)
    _run(stub, _bar(101.0, 90.01, 95.0))
    assert calls == []
    _run(stub, _bar(101.0, 90.0, 95.0), "REVERSE_SHORT")
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state["long"] = False
    state["pending"] = True
    _run(stub, _bar(101.0, 90.0, 95.0), "ENTER_SHORT")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(101.0, 90.0, 95.0), "ENTER_SHORT")
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 95.0)


def test_v3_short_stop_and_unrecorded_position_close():
    stub, calls, _ = _signal_stub(short=True, avg_px_open=100.0)
    _run(stub, _bar(109.99, 99.0, 105.0))
    assert calls == []
    _run(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True, records=False)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


if __name__ == "__main__":
    unittest.main()
