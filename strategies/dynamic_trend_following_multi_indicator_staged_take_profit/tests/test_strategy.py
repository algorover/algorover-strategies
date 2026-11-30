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
from strategies import dynamic_trend_following_multi_indicator_staged_take_profit as strategy_package
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit import (
    strategy as strategy_module,
)
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit.strategy import (
    DynamicTrendFollowingStrategy,
    DynamicTrendFollowingStrategyConfig,
)
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit.strategy import (
    adjusted_second_target,
)
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit.strategy import fmz_signal
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit.strategy import (
    initial_risk_levels,
)
from strategies.dynamic_trend_following_multi_indicator_staged_take_profit.strategy import (
    risk_size_multiplier,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Strategy = DynamicTrendFollowingStrategy
CONFIG_CLS = DynamicTrendFollowingStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-trend-following-multi-indicator-staged-take-profit"
LEGACY_NOTIONAL = 0.4
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"first_take_profit_qty_pct": 120.0},
    {"fast_length": 20},
]


class SourceBehaviorTest(unittest.TestCase):
    def test_signal_preserves_macd_cross_and_direction(self) -> None:
        self.assertEqual(fmz_signal(105.0, 100.0, 60.0, 2.0, 1.0, 0.5, 1.5), "LONG")
        self.assertEqual(fmz_signal(95.0, 100.0, 40.0, -2.0, -1.0, -0.5, -1.5), "SHORT")
        self.assertIsNone(fmz_signal(105.0, 100.0, 70.0, 2.0, 1.0, 0.5, 1.5))
        self.assertIsNone(fmz_signal(95.0, 100.0, 30.0, -2.0, -1.0, -0.5, -1.5))

    def test_position_sizing_preserves_risk_formula_and_cap(self) -> None:
        # Source: min(1000 * 0.05 * 3 / 2, 0.4 * 1000) = 75 notional; managed cap 1000 * 3 * 0.1333.
        cap = 1000.0 * 3.0 * 0.13333333
        self.assertAlmostEqual(cap * risk_size_multiplier(2.0, 0.13333333), 75.0, places=4)
        self.assertAlmostEqual(cap * risk_size_multiplier(0.1, 0.13333333), cap)

    def test_staged_targets_preserve_source_percentages(self) -> None:
        long_levels = initial_risk_levels(100.0, "LONG", 5.0, 8.0, 12.0)
        short_levels = initial_risk_levels(100.0, "SHORT", 5.0, 8.0, 12.0)
        for actual, expected in zip(long_levels, (95.0, 108.0, 112.0), strict=True):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(short_levels, (105.0, 92.0, 88.0), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(adjusted_second_target(110.0, "LONG"), 114.4)
        self.assertAlmostEqual(adjusted_second_target(90.0, "SHORT"), 86.4)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=5,
            slow_length=15,
            rsi_length=7,
            atr_period=10,
            stop_loss_pct=5.0,
            first_take_profit_pct=8.0,
            second_take_profit_pct=12.0,
            first_take_profit_qty_pct=50.0,
            warmup_days=35,
        )
        self.assertEqual(
            (
                config.fast_length,
                config.slow_length,
                config.rsi_length,
                config.atr_period,
                config.stop_loss_pct,
                config.first_take_profit_pct,
                config.second_take_profit_pct,
                config.first_take_profit_qty_pct,
            ),
            (5, 15, 7, 10, 5.0, 8.0, 12.0, 50.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicTrendFollowingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreater(config.warmup_days, 0)
        self.assertLessEqual(config.first_take_profit_qty_pct, 100.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_trend_following_multi_indicator_staged_take_profit",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicTrendFollowingStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicTrendFollowingStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicTrendFollowingStrategy", "DynamicTrendFollowingStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-trend-following-multi-indicator-staged-take-profit")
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


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close=None):
    close = (high + low) / 2 if close is None else close
    return SimpleNamespace(
        bar_type=BAR,
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


class _Qty(float):
    def as_double(self):
        return float(self)


def _manage_stub(*, long=True, quantity=2.0, open_positions=None, qty_pct=50.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0, quantity=quantity)]
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: _Qty(int(raw * 100) / 100)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               first_take_profit_pct=8.0, second_take_profit_pct=12.0,
                               first_take_profit_qty_pct=qty_pct),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        partial_take_profit_triggered=False, second_take_profit_price=None,
        _exit_pending=False,
        _has_pending_orders=lambda: False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *a: calls.append(("enter",) + a),
        log=SimpleNamespace(warning=lambda msg: None),
    )
    for name in ("_open_position", "_average_entry", "_latch_exit", "_submit_partial_take_profit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_risk_multiplier_is_bounded():
    assert risk_size_multiplier(2.0, 0.13333333) == pytest.approx(0.05 / (2.0 * 0.13333333))
    assert risk_size_multiplier(0.01, 0.13333333) == 1.0
    assert 0.0 < risk_size_multiplier(1e6, 0.13333333) <= 1.0


def test_enter_passes_bounded_multiplier_to_sizing():
    seen = []
    stub = SimpleNamespace(
        config=SimpleNamespace(order_fraction=0.13333333, instrument_id=INSTRUMENT),
        _quantity=lambda price, multiplier: seen.append((price, multiplier)),
    )
    Strategy._enter(stub, OrderSide.BUY, 100.0, 2.0)
    assert seen == [(100.0, pytest.approx(0.05 / (2.0 * 0.13333333)))]


def test_max_multiplier_stays_inside_cap(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = Strategy._quantity(stub, 100.0, 1.0)
    assert float(quantity) * 100.0 * 2.0 <= cfg.initial_capital * cfg.max_equivalent_leverage
    assert _event(capsys)["context"]["strategy_size_multiplier"] == 1.0


def test_first_target_partially_closes_current_position_reduce_only():
    stub, calls, _ = _manage_stub(quantity=3.0)
    assert Strategy._manage_open_position(stub, _market_bar(108.0, 101.0), 104.0, "LONG") is True
    order = calls[-1][1]
    assert order["reduce_only"] is True and order["order_side"] == OrderSide.SELL
    assert float(order["quantity"]) == pytest.approx(1.5)
    assert stub.partial_take_profit_triggered is True
    assert stub.second_take_profit_price == pytest.approx(108.0 * 1.04)
    assert stub._exit_pending is False


def test_stop_latches_reduce_only():
    stub, calls, _ = _manage_stub()
    assert Strategy._manage_open_position(stub, _market_bar(101.0, 95.0), 100.0, "LONG") is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_second_target_latches_exit():
    stub, calls, _ = _manage_stub(long=False)
    stub.partial_take_profit_triggered = True
    stub.second_take_profit_price = 88.0
    assert Strategy._manage_open_position(stub, _market_bar(99.0, 88.0), 95.0, "SHORT") is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_strategy_record_is_closed():
    stub, calls, _ = _manage_stub(open_positions=[])
    assert Strategy._manage_open_position(stub, _market_bar(101.0, 99.0), 100.0, "LONG") is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _manage_stub(open_positions=[])
    stub._has_pending_orders = lambda: True
    assert Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    stub._has_pending_orders = lambda: False
    assert Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
