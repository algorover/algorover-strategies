from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy import DynamicSelfAdaptiveKaufmanTrendStrategy
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy import DynamicSelfAdaptiveKaufmanTrendStrategyConfig
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy.strategy import AverageTrueRange
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy.strategy import KaufmanMovingAverage
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy.strategy import fmz_pip_distance
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy.strategy import source_target_side
from strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strategy = DynamicSelfAdaptiveKaufmanTrendStrategy
CONFIG_CLS = DynamicSelfAdaptiveKaufmanTrendStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-self-adaptive-kaufman-moving-average-trend-tracking-strategy"
# Legacy fixed quantity 1.0 HYPE at the benchmark-window median close 61.133 / 100000.
LEGACY_NOTIONAL = 1.0 * 61.133 / 100000.0
STOP_PARAMS = ("stop_loss_pct",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class IndicatorTest(unittest.TestCase):
    def test_kama_waits_for_source_length_and_seeds_with_current_close(self) -> None:
        indicator = KaufmanMovingAverage(length=2, fast_length=2, slow_length=30)
        self.assertIsNone(indicator.update(100.0))
        self.assertIsNone(indicator.update(101.0))
        self.assertEqual(indicator.update(102.0), 102.0)

    def test_kama_preserves_zero_volatility_branch(self) -> None:
        indicator = KaufmanMovingAverage(length=2, fast_length=2, slow_length=30)
        indicator.update(100.0)
        indicator.update(100.0)
        self.assertEqual(indicator.update(100.0), 100.0)

    def test_atr_uses_wilder_smoothing(self) -> None:
        indicator = AverageTrueRange(period=2)
        self.assertIsNone(indicator.update(101.0, 99.0, 100.0))
        self.assertEqual(indicator.update(103.0, 100.0, 102.0), 2.5)
        self.assertEqual(indicator.update(104.0, 102.0, 103.0), 2.25)

    def test_fmz_pip_distance_preserves_source_rounding(self) -> None:
        self.assertAlmostEqual(fmz_pip_distance(2.345, 0.01), 23.45)


class SignalTest(unittest.TestCase):
    def test_direction_reverses_an_opposite_position(self) -> None:
        self.assertEqual(
            source_target_side(
                current_side=-1,
                is_green=True,
                crossed_above_stop=False,
                crossed_below_stop=False,
            ),
            1,
        )

    def test_stop_cross_can_close_without_a_direction_reversal(self) -> None:
        self.assertEqual(
            source_target_side(
                current_side=-1,
                is_green=False,
                crossed_above_stop=True,
                crossed_below_stop=False,
            ),
            0,
        )

    def test_same_direction_holds_without_stop_cross(self) -> None:
        self.assertEqual(
            source_target_side(
                current_side=1,
                is_green=True,
                crossed_above_stop=False,
                crossed_below_stop=False,
            ),
            1,
        )


class ConfigTest(unittest.TestCase):
    def test_explicit_fmz_defaults_are_representable(self) -> None:
        config = DynamicSelfAdaptiveKaufmanTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            fast_length=2,
            slow_length=30,
            warmup_days=2,
            trade_start_ns=1,
        )
        self.assertEqual((config.length, config.fast_length, config.slow_length), (14, 2, 30))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicSelfAdaptiveKaufmanTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy as package

        self.assertEqual(
            package.__all__,
            [
                "DynamicSelfAdaptiveKaufmanTrendStrategyConfig",
                "DynamicSelfAdaptiveKaufmanTrendStrategy",
            ],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_self_adaptive_kaufman_moving_average_trend_tracking_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DynamicSelfAdaptiveKaufmanTrendStrategyConfig)
        self.assertIs(descriptor.strategy_cls, DynamicSelfAdaptiveKaufmanTrendStrategy)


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




def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_opposite_target_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    Strategy._submit_market_target(stub, 1, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flat_target_enters_and_zero_target_closes_reduce_only():
    stub, calls, _ = _stub()
    Strategy._submit_market_target(stub, -1, 100.0)
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _stub(long=True)
    Strategy._submit_market_target(stub, 0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(long=True)
    Strategy._submit_market_target(stub, 1, 100.0)
    assert calls == []


def test_stop_loss_boundaries_use_actual_average_entry():
    stub, _, _ = _stub(long=True)
    assert not Strategy._stop_hit(stub, 101.0, 95.01, is_long=True)
    assert Strategy._stop_hit(stub, 101.0, 95.0, is_long=True)
    assert not Strategy._stop_hit(stub, 104.99, 99.0, is_long=False)
    assert Strategy._stop_hit(stub, 105.0, 99.0, is_long=False)
    stub, _, _ = _stub(long=True, open_positions=[])
    assert Strategy._stop_hit(stub, 101.0, 99.0, is_long=True)


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_loss_latches_and_suppresses_target_orders():
    stub, calls, state = _stub(long=True)
    stub.atr = SimpleNamespace(update=lambda h, l, c: None)
    stub.kama = SimpleNamespace(update=lambda c: None)
    Strategy._process_bar(stub, _bar(101.0, 95.0, 95.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, positions=[], pending=True)
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True
    state["pending"] = False
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
