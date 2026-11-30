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
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_trend_momentum_crossover as strategy_package
from strategies.dynamic_trend_momentum_crossover.strategy import DynamicTrendMomentumCrossoverConfig
from strategies.dynamic_trend_momentum_crossover import strategy as strategy_module
from strategies.dynamic_trend_momentum_crossover.strategy import DynamicTrendMomentumCrossover
from strategies.dynamic_trend_momentum_crossover.strategy import signal_action

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strategy = DynamicTrendMomentumCrossover
CONFIG_CLS = DynamicTrendMomentumCrossoverConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-trend-momentum-crossover"
LEGACY_NOTIONAL = 0.1
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"short_ema_length": 30},
]


class SignalRulesTest(unittest.TestCase):
    def test_entries_require_ema_cross_and_macd_confirmation(self) -> None:
        self.assertEqual(signal_action(9.0, 10.0, 11.0, 10.0, 1.0, 0.5, "FLAT"), "ENTER_LONG")
        self.assertEqual(signal_action(11.0, 10.0, 9.0, 10.0, -1.0, -0.5, "FLAT"), "ENTER_SHORT")
        self.assertIsNone(signal_action(9.0, 10.0, 11.0, 10.0, 0.5, 1.0, "FLAT"))

    def test_macd_reversal_exits_each_position_direction(self) -> None:
        self.assertEqual(signal_action(11.0, 10.0, 12.0, 10.0, -0.1, 0.1, "LONG"), "EXIT_LONG")
        self.assertEqual(signal_action(9.0, 10.0, 8.0, 10.0, 0.1, -0.1, "SHORT"), "EXIT_SHORT")

    def test_opposite_confirmed_cross_reverses_position(self) -> None:
        self.assertEqual(signal_action(11.0, 10.0, 9.0, 10.0, -1.0, -0.5, "LONG"), "ENTER_SHORT")
        self.assertEqual(signal_action(9.0, 10.0, 11.0, 10.0, 1.0, 0.5, "SHORT"), "ENTER_LONG")


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicTrendMomentumCrossoverConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            short_ema_length=12,
            long_ema_length=26,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            stop_loss_pct=2.0,
            take_profit_pct=5.0,
            warmup_days=2,
        )
        self.assertEqual((config.short_ema_length, config.long_ema_length), (12, 26))
        self.assertEqual((config.macd_fast_length, config.macd_slow_length, config.macd_signal_length), (12, 26, 9))
        self.assertEqual((config.stop_loss_pct, config.take_profit_pct), (2.0, 5.0))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicTrendMomentumCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_ema_length, config.long_ema_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.macd_slow_length + config.macd_signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_trend_momentum_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicTrendMomentumCrossover")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicTrendMomentumCrossoverConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicTrendMomentumCrossover", "DynamicTrendMomentumCrossoverConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-trend-momentum-crossover")
        self.assertTrue(payload["version"])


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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close=None):
    close = (high + low) / 2 if close is None else close
    return SimpleNamespace(
        bar_type=BAR,
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(monkeypatch, *, long=False, short=False, pending=False, action=None,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    monkeypatch.setattr(strategy_module, "signal_action", lambda *a: action)
    ready = SimpleNamespace(update_raw=lambda v: None, initialized=True, value=1.0)
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        short_ema=ready, long_ema=ready,
        macd=SimpleNamespace(update_raw=lambda v: None, initialized=True, line=1.0,
                             signal=SimpleNamespace(value=0.5)),
        previous_short_ema=1.0, previous_long_ema=1.0,
        _exit_pending=False, _deferred_entry=None,
        stop_loss_hit=Strategy.stop_loss_hit,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_position", "_average_entry", "_latch_exit", "_is_flat", "_reverse_or_enter"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed(monkeypatch):
    stub, calls, state = _bar_stub(monkeypatch, short=True, action="ENTER_LONG")
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_reversal_not_opened_while_still_exposed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, action="ENTER_SHORT")
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_same_side_signal_keeps_brackets(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, action="ENTER_LONG")
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert calls == []


def test_stop_backstop_latches_reduce_only_and_blocks_entry(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, action="ENTER_SHORT")
    Strategy._process_bar(stub, _market_bar(101.0, 98.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_signal_exit_latches(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, action="EXIT_LONG")
    Strategy._process_bar(stub, _market_bar(101.0, 99.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, open_positions=[])
    Strategy._process_bar(stub, _market_bar(101.0, 99.0), trade=True)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, pending=True, action="ENTER_LONG")
    stub._exit_pending = True
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
