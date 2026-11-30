from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import ema_volatility_crossover as strategy_package
from strategies.ema_volatility_crossover.strategy import EmaVolatilityCrossoverStrategyConfig
from strategies.ema_volatility_crossover.strategy import _RollingPopulationStdDev
from strategies.ema_volatility_crossover.strategy import entry_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_fast_cross_above_and_rising_volatility(self) -> None:
        side = entry_signal(
            previous_fast_ema=99.0,
            previous_slow_ema=100.0,
            fast_ema=101.0,
            slow_ema=100.0,
            previous_volatility=2.0,
            volatility=2.1,
        )
        self.assertEqual(side, "long")

    def test_short_requires_slow_cross_above_and_falling_volatility(self) -> None:
        side = entry_signal(
            previous_fast_ema=101.0,
            previous_slow_ema=100.0,
            fast_ema=99.0,
            slow_ema=100.0,
            previous_volatility=2.0,
            volatility=1.9,
        )
        self.assertEqual(side, "short")

    def test_equal_volatility_rejects_both_directions(self) -> None:
        long_side = entry_signal(
            previous_fast_ema=99.0,
            previous_slow_ema=100.0,
            fast_ema=101.0,
            slow_ema=100.0,
            previous_volatility=2.0,
            volatility=2.0,
        )
        short_side = entry_signal(
            previous_fast_ema=101.0,
            previous_slow_ema=100.0,
            fast_ema=99.0,
            slow_ema=100.0,
            previous_volatility=2.0,
            volatility=2.0,
        )
        self.assertIsNone(long_side)
        self.assertIsNone(short_side)

    def test_population_standard_deviation_matches_source_semantics(self) -> None:
        indicator = _RollingPopulationStdDev(4)
        for value in (1.0, 2.0, 3.0, 4.0):
            indicator.update_raw(value)
        self.assertAlmostEqual(indicator.value, 1.118033988749895)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = EmaVolatilityCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_plot_period=3,
            ema_fast_period=9,
            ema_slow_period=30,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
            band_length=20,
            band_multiplier=2.0,
            volatility_period=20,
            warmup_days=45,
        )
        self.assertEqual(config.ema_plot_period, 3)
        self.assertEqual(config.ema_fast_period, 9)
        self.assertEqual(config.ema_slow_period, 30)
        self.assertEqual(config.macd_fast_period, 12)
        self.assertEqual(config.macd_slow_period, 26)
        self.assertEqual(config.macd_signal_period, 9)
        self.assertEqual(config.band_length, 20)
        self.assertEqual(config.band_multiplier, 2.0)
        self.assertEqual(config.volatility_period, 20)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = EmaVolatilityCrossoverStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_period, config.ema_slow_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)
        self.assertGreaterEqual(config.warmup_days, config.ema_slow_period)
        self.assertGreaterEqual(config.warmup_days, config.volatility_period + 1)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "ema_volatility_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "EmaVolatilityCrossoverStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "EmaVolatilityCrossoverStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["EmaVolatilityCrossoverStrategy", "EmaVolatilityCrossoverStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "ema-volatility-crossover")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_volatility_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaVolatilityCrossoverStrategy
V3_CONFIG = strategy_module.EmaVolatilityCrossoverStrategyConfig
SIZING = V3_CLASS._qty
SLUG = "ema-volatility-crossover"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}])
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
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              records=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "records": records}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (live["long"] or live["short"]) and live["records"] else []),
        _exit_pending=False, _deferred_entry=None,
        _process_bar=lambda bar, trade: side,
        _has_pending_orders=lambda: live["pending"],
        _enter=lambda s, price: calls.append(("enter", s, price)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_position_side"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_preset_order_fraction_matches_legacy_one_eth_at_median_price():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 1860.57 / (5000.0 * 1.0), abs=1e-6)
    # Per-order notional stays far above Binance ETHUSDT perpetual minimums (20 USDT / 0.001).
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] > 20.0


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, live = _bar_stub(short=True, side="long")
    V3_CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, live = _bar_stub(short=True, side="long")
    V3_CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    live["short"] = False
    live["pending"] = True
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still pending
    stub, calls, live = _bar_stub(short=True, side="long")
    V3_CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    live["short"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", "long", 101.0)


def test_v3_stop_loss_boundaries_scaled_and_latched():
    stub, calls, _ = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, side="long")
    V3_CLASS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_v3_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _bar_stub(long=True, records=False)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 80.0, 85.0))
    live["long"] = False
    live["pending"] = True
    stub._process_bar = lambda bar, trade: "short"
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "short", 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, side="long")
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
