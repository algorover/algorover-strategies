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

from strategies.dynamic_stop_loss_multi_period_rsi_trend_following import (
    DynamicStopLossMultiPeriodRsiTrendFollowing,
)
from strategies.dynamic_stop_loss_multi_period_rsi_trend_following import (
    DynamicStopLossMultiPeriodRsiTrendFollowingConfig,
)
from strategies.dynamic_stop_loss_multi_period_rsi_trend_following.strategy import (
    entry_direction,
)
from strategies.dynamic_stop_loss_multi_period_rsi_trend_following.strategy import (
    exit_levels,
)
from strategies.dynamic_stop_loss_multi_period_rsi_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DynamicStopLossMultiPeriodRsiTrendFollowing
CONFIG_CLS = DynamicStopLossMultiPeriodRsiTrendFollowingConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-stop-loss-multi-period-rsi-trend-following"
# Removed source inputs: 28.37 * 0.015 / (0.015 / 2) = 56.74 fixed notional / 100000.
LEGACY_NOTIONAL = 28.37 * 0.015 / (0.015 / 2) / 100000.0
STOP_PARAMS = ("stop_loss_multiplier",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_multiplier": 0.05},
]


class SignalTests(unittest.TestCase):
    def test_long_requires_crossover_and_strict_rsi_limit(self) -> None:
        values = {
            "previous_fast_ema": 9.0,
            "previous_slow_ema": 10.0,
            "fast_ema": 11.0,
            "slow_ema": 10.0,
            "rsi": 69.99,
        }
        self.assertEqual(entry_direction(**values), OrderSide.BUY)
        self.assertIsNone(entry_direction(**{**values, "rsi": 70.0}))
        self.assertIsNone(
            entry_direction(
                **{
                    **values,
                    "previous_fast_ema": 10.1,
                    "previous_slow_ema": 10.0,
                }
            )
        )

    def test_short_requires_crossunder_and_strict_rsi_limit(self) -> None:
        values = {
            "previous_fast_ema": 11.0,
            "previous_slow_ema": 10.0,
            "fast_ema": 9.0,
            "slow_ema": 10.0,
            "rsi": 30.01,
        }
        self.assertEqual(entry_direction(**values), OrderSide.SELL)
        self.assertIsNone(entry_direction(**{**values, "rsi": 30.0}))

    def test_source_fixed_notional_maps_to_order_fraction(self) -> None:
        preset = json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))
        cfg = preset["strategy"]
        self.assertAlmostEqual(
            cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"], 56.74,
        )

    def test_exit_levels_use_signal_close_and_distinct_multipliers(self) -> None:
        self.assertEqual(
            exit_levels(
                side=OrderSide.BUY,
                close=100.0,
                atr=5.0,
                stop_loss_multiplier=2.0,
                take_profit_multiplier=4.0,
            ),
            (90.0, 120.0),
        )
        self.assertEqual(
            exit_levels(
                side=OrderSide.SELL,
                close=100.0,
                atr=5.0,
                stop_loss_multiplier=2.0,
                take_profit_multiplier=4.0,
            ),
            (110.0, 80.0),
        )


class PackageTests(unittest.TestCase):
    def make_config(self) -> DynamicStopLossMultiPeriodRsiTrendFollowingConfig:
        """Return explicit config values matching the FMZ source defaults."""
        return DynamicStopLossMultiPeriodRsiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            take_profit_multiplier=4.0,
            stop_loss_multiplier=2.0,
            rsi_period=14,
            fast_ema_period=9,
            slow_ema_period=21,
            atr_period=14,
            atr_multiplier=1.5,
            warmup_days=30,
        )

    def test_fmz_defaults_are_represented_by_explicit_config(self) -> None:
        config = self.make_config()
        self.assertEqual(config.take_profit_multiplier, 4.0)
        self.assertEqual(config.stop_loss_multiplier, 2.0)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.fast_ema_period, 9)
        self.assertEqual(config.slow_ema_period, 21)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_multiplier, 1.5)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"]
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicStopLossMultiPeriodRsiTrendFollowingConfig(**strategy_values)

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.slow_ema_period, config.fast_ema_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_period)
        self.assertFalse(payload["backtest"]["download"])

    def test_package_discovery_exposes_exactly_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_stop_loss_multi_period_rsi_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DynamicStopLossMultiPeriodRsiTrendFollowing,
        )
        self.assertIs(
            descriptor.config_cls,
            DynamicStopLossMultiPeriodRsiTrendFollowingConfig,
        )

    def test_strategy_constructs_with_compiled_indicators(self) -> None:
        strategy = DynamicStopLossMultiPeriodRsiTrendFollowing(self.make_config())
        self.assertEqual(strategy.fast_ema.period, 9)
        self.assertEqual(strategy.slow_ema.period, 21)
        self.assertEqual(strategy.rsi.period, 14)
        self.assertEqual(strategy.atr.period, 14)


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




def _bar(close=100.0):
    price = SimpleNamespace(as_double=lambda: close)
    return SimpleNamespace(bar_type="BAR", high=price, low=price, close=price)


def _stub(*, long=False, short=False, pending=False, side=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_multiplier=2.0,
                               take_profit_multiplier=4.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _indicator_state=lambda: (10.0, 11.0, 50.0, 5.0),
        _update_indicators=lambda bar: None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda **kw: calls.append(("enter", kw["side"], kw["price"])),
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _signal(side):
    return patch.object(strategy_module, "entry_direction", return_value=side)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, pending=True)
    with _signal(OrderSide.BUY):
        Strategy.on_bar(stub, _bar())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 90.0, 120.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed and pending
    stub._deferred_entry = (OrderSide.BUY, 100.0, 90.0, 120.0)
    state.update(positions=[], pending=False)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flat_signal_submits_managed_bracket_and_same_side_does_not_add():
    stub, calls, _ = _stub()
    with _signal(OrderSide.SELL):
        Strategy.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _stub(long=True, pending=True)
    with _signal(OrderSide.BUY):
        Strategy.on_bar(stub, _bar())
    assert calls == []


def test_unprotected_position_closes_reduce_only_and_latches():
    stub, calls, state = _stub(long=True, pending=False)
    with _signal(OrderSide.SELL):
        Strategy.on_bar(stub, _bar())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state.update(long=False, positions=[], pending=True)
    with _signal(OrderSide.SELL):
        Strategy.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    with _signal(OrderSide.SELL):
        Strategy.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)
