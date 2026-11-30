from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.dynamic_trend_supertrend_triple_enhancement import strategy as strategy_module
from strategies.dynamic_trend_supertrend_triple_enhancement.strategy import CloseBasedStops
from strategies.dynamic_trend_supertrend_triple_enhancement.strategy import (
    DynamicTrendSupertrendTripleEnhancementStrategyConfig,
)
from strategies.dynamic_trend_supertrend_triple_enhancement.strategy import PineSupertrend
from strategies.dynamic_trend_supertrend_triple_enhancement.strategy import entry_signal

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = strategy_module.DynamicTrendSupertrendTripleEnhancementStrategy
CONFIG_CLS = strategy_module.DynamicTrendSupertrendTripleEnhancementStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-trend-supertrend-triple-enhancement"
LEGACY_NOTIONAL = 1.0 * 1860.175 / 50000.0
STOP_PARAM = "initial_stop_loss_points"
INVALID = [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"initial_stop_loss_points": 0.001},
    {"trail_points": 0.001},
]


class DynamicTrendSupertrendRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicTrendSupertrendTripleEnhancementStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_period=16,
            factor=3.02,
            ma_period=49,
            trail_points=70.0,
            initial_stop_loss_points=50.0,
        )
        self.assertEqual(config.atr_period, 16)
        self.assertEqual(config.factor, 3.02)
        self.assertEqual(config.ma_period, 49)
        self.assertEqual(config.trail_points, 70.0)
        self.assertEqual(config.initial_stop_loss_points, 50.0)

    def test_entry_direction_and_ema_confirmation_match_source(self) -> None:
        self.assertEqual(entry_signal(1, -1, 101.0, 100.0), "LONG")
        self.assertIsNone(entry_signal(1, -1, 99.0, 100.0))
        self.assertEqual(entry_signal(-1, 1, 99.0, 100.0), "SHORT")
        self.assertIsNone(entry_signal(-1, 1, 101.0, 100.0))
        self.assertIsNone(entry_signal(1, 1, 101.0, 100.0))

    def test_supertrend_uses_pine_direction_signs(self) -> None:
        indicator = PineSupertrend(factor=0.1, atr_period=1)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), 1)
        self.assertEqual(indicator.update(14.0, 12.0, 13.0), -1)
        self.assertEqual(indicator.update(10.0, 8.0, 9.0), 1)

    def test_long_stops_use_close_and_strict_trailing_cross(self) -> None:
        stops = CloseBasedStops(initial_points=50.0, trailing_points=70.0)
        stops.open("LONG", 100.0)
        self.assertIsNone(stops.update(170.0))
        self.assertEqual(stops.trailing_stop, 100.0)
        self.assertIsNone(stops.update(100.0))
        self.assertEqual(stops.update(99.0), "TRAILING")
        stops.open("LONG", 100.0)
        self.assertEqual(stops.update(50.0), "INITIAL")

    def test_short_stops_trail_down_and_use_strict_cross(self) -> None:
        stops = CloseBasedStops(initial_points=50.0, trailing_points=70.0)
        stops.open("SHORT", 200.0)
        self.assertIsNone(stops.update(130.0))
        self.assertEqual(stops.trailing_stop, 200.0)
        self.assertIsNone(stops.update(200.0))
        self.assertEqual(stops.update(201.0), "TRAILING")
        stops.open("SHORT", 200.0)
        self.assertEqual(stops.update(250.0), "INITIAL")

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicTrendSupertrendTripleEnhancementStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.ma_period)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_trend_supertrend_triple_enhancement",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(descriptor)


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(close):
    return SimpleNamespace(
        bar_type=BAR, ts_event=10,
        high=SimpleNamespace(as_double=lambda: close + 1.0),
        low=SimpleNamespace(as_double=lambda: close - 1.0),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(monkeypatch, *, long=False, short=False, pending=False, signal=None,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    monkeypatch.setattr(strategy_module, "entry_signal", lambda *a: signal)
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        supertrend=SimpleNamespace(update=lambda *a: -1),
        ema=SimpleNamespace(update=lambda close: close),
        stops=CloseBasedStops(initial_points=5.0, trailing_points=7.0),
        previous_direction=1,
        _exit_pending=False,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda signal, close: calls.append(("enter", signal, close)),
    )
    for name in ("_average_entry", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_enters(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, signal="SHORT")
    Strategy._process_bar(stub, _market_bar(100.0), allow_orders=True)
    assert calls == [("enter", "SHORT", 100.0)]


def test_no_entry_while_in_position(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, signal="SHORT")
    Strategy._process_bar(stub, _market_bar(100.0), allow_orders=True)
    assert calls == []


def test_stops_rebuilt_from_average_entry_and_latch(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, short=True)
    Strategy._process_bar(stub, _market_bar(103.0), allow_orders=True)
    assert calls == [] and stub.stops.initial_stop == pytest.approx(105.0)
    Strategy._process_bar(stub, _market_bar(105.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, open_positions=[])
    Strategy._process_bar(stub, _market_bar(100.0), allow_orders=True)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, pending=True, signal="LONG")
    stub._exit_pending = True
    Strategy._process_bar(stub, _market_bar(100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy._process_bar(stub, _market_bar(100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 100.0)


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type=BAR,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    Strategy.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
