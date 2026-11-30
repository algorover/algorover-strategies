from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_moving_average_bull_bear_conversion as strategy_package
from strategies.macd_moving_average_bull_bear_conversion.strategy import CrossRecord
from strategies.macd_moving_average_bull_bear_conversion.strategy import (
    MacdMovingAverageBullBearConversionStrategyConfig,
)
from strategies.macd_moving_average_bull_bear_conversion.strategy import signal_decision


class SignalRulesTest(unittest.TestCase):
    def test_short_requires_higher_price_and_weaker_positive_crossunder(self) -> None:
        decision, _, cross_under = signal_decision(
            previous_macd=2.0,
            previous_dea=1.0,
            macd=0.8,
            dea=1.0,
            previous_price_ema=110.0,
            previous_cross_over=None,
            previous_cross_under=CrossRecord(price=100.0, signal=1.0),
            position_side="flat",
            signal_comparison_factor=0.95,
        )
        self.assertEqual(decision.entry_side, "short")
        self.assertEqual(cross_under, CrossRecord(price=110.0, signal=0.8))

    def test_long_requires_lower_price_and_stronger_negative_crossover(self) -> None:
        decision, cross_over, _ = signal_decision(
            previous_macd=-2.0,
            previous_dea=-1.0,
            macd=-0.8,
            dea=-1.0,
            previous_price_ema=90.0,
            previous_cross_over=CrossRecord(price=100.0, signal=-1.0),
            previous_cross_under=None,
            position_side="flat",
            signal_comparison_factor=0.95,
        )
        self.assertEqual(decision.entry_side, "long")
        self.assertEqual(cross_over, CrossRecord(price=90.0, signal=-0.8))

    def test_first_cross_is_retained_without_entry(self) -> None:
        decision, cross_over, _ = signal_decision(
            previous_macd=-2.0,
            previous_dea=-1.0,
            macd=-0.8,
            dea=-1.0,
            previous_price_ema=90.0,
            previous_cross_over=None,
            previous_cross_under=None,
            position_side="flat",
            signal_comparison_factor=0.95,
        )
        self.assertIsNone(decision.entry_side)
        self.assertEqual(cross_over, CrossRecord(price=90.0, signal=-0.8))

    def test_position_exit_uses_retained_entry_cross_signal(self) -> None:
        decision, _, _ = signal_decision(
            previous_macd=-0.8,
            previous_dea=-1.0,
            macd=-1.1,
            dea=-1.0,
            previous_price_ema=95.0,
            previous_cross_over=CrossRecord(price=90.0, signal=-0.8),
            previous_cross_under=None,
            position_side="long",
            signal_comparison_factor=0.95,
        )
        self.assertTrue(decision.close_position)

    def test_dea_sign_change_exits_after_clearing_cross_record(self) -> None:
        decision, cross_over, _ = signal_decision(
            previous_macd=-0.2,
            previous_dea=-0.1,
            macd=0.2,
            dea=0.1,
            previous_price_ema=95.0,
            previous_cross_over=CrossRecord(price=90.0, signal=-0.8),
            previous_cross_under=None,
            position_side="long",
            signal_comparison_factor=0.95,
        )
        self.assertIsNone(cross_over)
        self.assertTrue(decision.close_position)

    def test_dea_half_plane_clears_opposite_cross_record(self) -> None:
        _, cross_over, cross_under = signal_decision(
            previous_macd=0.5,
            previous_dea=0.6,
            macd=0.7,
            dea=0.6,
            previous_price_ema=105.0,
            previous_cross_over=CrossRecord(price=90.0, signal=-0.8),
            previous_cross_under=CrossRecord(price=100.0, signal=0.8),
            position_side="flat",
            signal_comparison_factor=0.95,
        )
        self.assertIsNone(cross_over)
        self.assertEqual(cross_under, CrossRecord(price=100.0, signal=0.8))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMovingAverageBullBearConversionStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=12,
            slow_period=26,
            signal_period=7,
            price_ema_period=9,
            signal_comparison_factor=0.95,
            warmup_days=40,
        )
        self.assertEqual(config.fast_period, 12)
        self.assertEqual(config.slow_period, 26)
        self.assertEqual(config.signal_period, 7)
        self.assertEqual(config.price_ema_period, 9)
        self.assertEqual(config.signal_comparison_factor, 0.95)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMovingAverageBullBearConversionStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period + config.signal_period)
        self.assertLessEqual(config.signal_comparison_factor, 1.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_moving_average_bull_bear_conversion", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "MacdMovingAverageBullBearConversionStrategy",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MacdMovingAverageBullBearConversionStrategyConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MacdMovingAverageBullBearConversionStrategy",
                "MacdMovingAverageBullBearConversionStrategyConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-moving-average-bull-bear-conversion")


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.macd_moving_average_bull_bear_conversion import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdMovingAverageBullBearConversionStrategy
CONFIG_CLS = strategy_module.MacdMovingAverageBullBearConversionStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-moving-average-bull-bear-conversion"
LEGACY_NOTIONAL = 0.372035
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_position_side", "_has_pending_orders"]
Decision = strategy_module.SignalDecision


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, decision=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _process_bar=lambda bar, trade: decision,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(decision=Decision("long", False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", "long", 100.0)]
    stub, calls, _ = _bar_stub(decision=Decision("short", False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", "short", 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _bar_stub(short=True, decision=Decision("long", True))
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == ("long", 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", "long", 100.0) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, decision=Decision("short", False))
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, decision=Decision("short", False))
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_signal_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, decision=Decision(None, True))
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and not _entries(calls)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, decision=Decision("short", False), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 92.01, 95.0))
    assert ("cancel",) not in calls
    stub, calls, _ = _bar_stub(long=True, decision=Decision("short", False), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 92.0, 95.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(108.0, 100.0, 105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, decision=Decision("long", False), open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, decision=Decision("long", False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == "long"


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, decision=Decision("long", False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, decision=Decision("long", False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
