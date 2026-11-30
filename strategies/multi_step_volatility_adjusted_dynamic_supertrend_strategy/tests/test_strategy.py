from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.multi_step_volatility_adjusted_dynamic_supertrend_strategy.strategy import DynamicVegasSuperTrend
from strategies.multi_step_volatility_adjusted_dynamic_supertrend_strategy.strategy import MultiStepVolatilityAdjustedDynamicSuperTrendConfig
from strategies.multi_step_volatility_adjusted_dynamic_supertrend_strategy.strategy import desired_position_side
from strategies.multi_step_volatility_adjusted_dynamic_supertrend_strategy.strategy import take_profit_levels


STRATEGY_NAME = "multi_step_volatility_adjusted_dynamic_supertrend_strategy"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_config_construction_preserves_fmz_defaults(self) -> None:
        config = MultiStepVolatilityAdjustedDynamicSuperTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            trade_direction="Both",
            atr_period=10,
            vegas_window=100,
            supertrend_multiplier=5.0,
            volatility_adjustment=5.0,
            use_take_profit=True,
            take_profit_percent_1=3.0,
            take_profit_percent_2=6.0,
            take_profit_percent_3=12.0,
            take_profit_percent_4=21.0,
            take_profit_amount_1=25.0,
            take_profit_amount_2=20.0,
            take_profit_amount_3=10.0,
            take_profit_amount_4=15.0,
            number_of_steps=4,
        )
        self.assertEqual(config.trade_direction, "Both")
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.vegas_window, 100)
        self.assertEqual(config.number_of_steps, 4)
        self.assertEqual(
            (
                config.take_profit_amount_1,
                config.take_profit_amount_2,
                config.take_profit_amount_3,
                config.take_profit_amount_4,
            ),
            (25.0, 20.0, 10.0, 15.0),
        )

    def test_dynamic_supertrend_warms_on_the_vegas_window(self) -> None:
        indicator = DynamicVegasSuperTrend(atr_period=10, vegas_window=100, multiplier=5.0, volatility_adjustment=5.0)
        for index in range(99):
            close = 100.0 + index * 0.1
            self.assertIsNone(indicator.update(close + 1.0, close - 1.0, close))
        trend = indicator.update(111.0, 109.0, 110.0)
        self.assertEqual(trend, 1)
        self.assertTrue(indicator.initialized)

    def test_direction_choice_preserves_long_and_short_signals(self) -> None:
        self.assertEqual(desired_position_side(1, "Both"), 1)
        self.assertEqual(desired_position_side(-1, "Both"), -1)
        self.assertEqual(desired_position_side(-1, "Long"), 0)
        self.assertEqual(desired_position_side(1, "Short"), 0)

    def test_take_profit_levels_preserve_order_side_and_partial_amounts(self) -> None:
        percentages = (3.0, 6.0, 12.0, 21.0)
        amounts = (25.0, 20.0, 10.0, 15.0)
        long_levels = take_profit_levels(100.0, 1, percentages, amounts, 4)
        short_levels = take_profit_levels(100.0, -1, percentages, amounts, 4)
        self.assertEqual([amount for _, amount in long_levels], [25.0, 20.0, 10.0, 15.0])
        self.assertEqual([amount for _, amount in short_levels], [25.0, 20.0, 10.0, 15.0])
        for actual, expected in zip(
            [price for price, _ in long_levels],
            [103.0, 106.0, 112.0, 121.0],
            strict=True,
        ):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(
            [price for price, _ in short_levels],
            [97.0, 94.0, 88.0, 79.0],
            strict=True,
        ):
            self.assertAlmostEqual(actual, expected)


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MultiStepVolatilityAdjustedDynamicSuperTrendConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLessEqual(config.number_of_steps, 4)
        self.assertGreater(config.warmup_days * 24, config.vegas_window)

    def test_local_discovery_resolves_exact_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(STRATEGY_NAME, strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, MultiStepVolatilityAdjustedDynamicSuperTrendConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "MultiStepVolatilityAdjustedDynamicSuperTrendStrategy")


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

from strategies.multi_step_volatility_adjusted_dynamic_supertrend_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MultiStepVolatilityAdjustedDynamicSuperTrendStrategy
CONFIG_CLS = strategy_module.MultiStepVolatilityAdjustedDynamicSuperTrendConfig
SIZE_METHOD = "_qty"
SLUG = "multi-step-volatility-adjusted-dynamic-supertrend-strategy"
LEGACY_NOTIONAL = 10.0 * 0.001860175
INVALID = [{"order_fraction": 0.003, "max_total_exposure_fraction": 0.00223221},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}]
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


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=10**19,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, trend=1, avg_px_open=100.0,
          open_positions=None, direction="Both"):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=5.0,
                               trade_direction=direction, trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None, _take_profit_side=0,
        _has_pending=lambda: st["pending"],
        _trend=lambda bar: trend,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _ensure_take_profit_orders=lambda side: calls.append(("tp", side)),
    )
    for name in ("_process_bar", "_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_stage"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_trend_enters_after_cancelling_leftover_orders():
    stub, calls, _ = _stub(trend=1)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _stub(trend=-1)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("enter", OrderSide.SELL, 100.0)]


def test_same_trend_only_maintains_take_profits():
    stub, calls, _ = _stub(long=True, trend=1)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("tp", 1)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, st = _stub(long=True, trend=-1)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _entries(calls)  # still exposed
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["positions"], st["long"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0) and stub._deferred_entry is None


def test_direction_filter_closes_without_entry():
    stub, calls, _ = _stub(long=True, trend=-1, direction="Long")
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry is None


def test_percent_stop_from_average_entry_latches_without_entry():
    lower = 100.0 * 95.0 / 100.0
    stub, calls, _ = _stub(long=True, trend=1)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert calls == [("tp", 1)]
    stub, calls, _ = _stub(long=True, trend=1)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, trend=-1)
    Strategy.on_bar(stub, _market_bar(105.0, 100.0, 104.0))
    assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry_and_missing_record_closed():
    stub, calls, _ = _stub(long=True, trend=1, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, 190.5, 200.0))
    assert calls == [("tp", 1)]
    Strategy.on_bar(stub, _market_bar(201.0, 190.0, 200.0))
    assert calls[-2:] == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, trend=1, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_then_trend_may_reenter():
    stub, calls, st = _stub(pending=True, trend=1)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    st["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_take_profit_orders_are_reduce_only():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", number_of_steps=4,
                               **{f"take_profit_percent_{i}": p for i, p in zip(range(1, 5), (3.0, 6.0, 12.0, 21.0))},
                               **{f"take_profit_amount_{i}": a for i, a in zip(range(1, 5), (25.0, 20.0, 10.0, 15.0))}),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw, make_price=lambda p: p),
        order_factory=SimpleNamespace(limit=lambda **kw: SimpleNamespace(**kw)),
        submit_order=submitted.append, _take_profit_side=0,
        _position_state=lambda: (1, 10.0, 100.0), log=SimpleNamespace(warning=lambda m: None),
    )
    Strategy._ensure_take_profit_orders(stub, 1)
    assert len(submitted) == 4 and all(order.reduce_only for order in submitted)
    assert sum(order.quantity for order in submitted) == pytest.approx(7.0)
