from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.glory_hole_breakout import GloryHoleBreakout
from strategies.glory_hole_breakout import GloryHoleBreakoutConfig
from strategies.glory_hole_breakout.strategy import PineAdx
from strategies.glory_hole_breakout.strategy import SignalEngine
from strategies.glory_hole_breakout.strategy import select_source


class PineAdxTest(unittest.TestCase):
    def test_adx_initializes_after_both_wilder_windows(self) -> None:
        indicator = PineAdx(di_length=14, adx_smoothing=14)
        values = [indicator.update(101.0 + index, 99.0 + index, 100.0 + index) for index in range(28)]
        self.assertIsNone(values[26])
        self.assertAlmostEqual(values[27], 100.0)  # type: ignore[arg-type]


class SignalEngineTest(unittest.TestCase):
    def test_source_variants_match_pine_formulas(self) -> None:
        expected = {
            "close": 12.0,
            "high": 14.0,
            "low": 8.0,
            "open": 10.0,
            "hl2": 11.0,
            "hlc3": 34.0 / 3.0,
            "hlcc4": 11.5,
            "ohlc4": 11.0,
        }
        for source, value in expected.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(select_source(source, 10.0, 14.0, 8.0, 12.0), value)

    def test_bullish_source_condition_emits_long(self) -> None:
        engine = SignalEngine(3, "close", 30.0, 2, 2)
        bars = [
            (99.0, 101.0, 98.0, 100.0),
            (100.0, 102.0, 99.0, 101.0),
            (103.0, 104.0, 101.0, 103.5),
            (104.0, 105.0, 102.0, 104.5),
        ]
        signals = [engine.update(*bar) for bar in bars]
        self.assertEqual(signals[-1], "LONG")

    def test_bearish_source_condition_emits_short(self) -> None:
        engine = SignalEngine(3, "close", 30.0, 2, 2)
        bars = [
            (105.0, 106.0, 103.0, 104.0),
            (104.0, 105.0, 102.0, 103.0),
            (101.0, 103.0, 100.0, 100.5),
            (100.0, 102.0, 99.0, 99.5),
        ]
        signals = [engine.update(*bar) for bar in bars]
        self.assertEqual(signals[-1], "SHORT")


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = GloryHoleBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.sma_length, 20)
        self.assertEqual(config.source, "close")
        self.assertEqual(config.adx_threshold, 30.0)
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 14)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = GloryHoleBreakoutConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            sma_length=values["sma_length"],
            source=values["source"],
            adx_threshold=values["adx_threshold"],
            adx_smoothing=values["adx_smoothing"],
            di_length=values["di_length"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.sma_length)
        self.assertIsInstance(GloryHoleBreakout(config), GloryHoleBreakout)

    def test_discovery_resolves_exact_export_pair(self) -> None:
        descriptor = resolve_strategy(
            "glory_hole_breakout", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, GloryHoleBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, GloryHoleBreakout)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            GloryHoleBreakout(
                GloryHoleBreakoutConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.glory_hole_breakout import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.GloryHoleBreakout
V3_CONFIG = strategy_module.GloryHoleBreakoutConfig
SIZING = V3_CLASS._qty
SLUG = "glory-hole-breakout"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.6}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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

V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
V3_NO_SIGNAL = None
V3_LONG_SIGNAL = "LONG"
V3_SHORT_SIGNAL = "SHORT"


def V3_PATCH(stub, signals, calls):
    stub.config.bar_type = V3_BAR
    stub._update_signal = lambda bar: signals


def test_v3_preset_maps_fixed_quantity_at_benchmark_median_price():
    cfg = _preset()["strategy"]
    # 1.0 BTC x median BTCUSDT daily close 64338.1 (2026-06-13..2026-09-11) / 100000.
    assert cfg["order_fraction"] == pytest.approx(1.0 * 64338.1 / 100000.0, abs=1e-4)


def test_v3_reversal_cancels_and_closes_before_deferring():
    stub, calls, _ = _v3_stub(long=True, signals="SHORT")
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)


V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def _v3_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
             record=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (live["long"] or live["short"]) and record else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    V3_PATCH(stub, signals, calls)
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def _v3_closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


def test_v3_stop_loss_boundaries_scaled_and_latched():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _v3_stub(short=True, signals=V3_NO_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(109.99, 99.0, 105.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_restart_without_state_rebuilds_stop_from_average_fill():
    stub, calls, _ = _v3_stub(short=True, signals=V3_NO_SIGNAL, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _v3_bar(219.99, 199.0, 210.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(220.0, 199.0, 210.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL, record=False)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_stop_exit_latches_and_never_reverses_on_that_bar():
    stub, calls, live = _v3_stub(long=True, signals=V3_SHORT_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 80.0, 85.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None
    live["long"] = False
    live["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_v3_reversal_opens_only_after_flat_without_pending():
    stub, calls, live = _v3_stub(short=True, signals="LONG")
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    live["short"] = False
    live["pending"] = True
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    live["pending"] = False
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


if __name__ == "__main__":
    unittest.main()
