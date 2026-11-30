import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dynamic_multi_timeframe_pivot_trend_breakthrough import (
    DynamicMultiTimeframePivotTrendBreakthrough,
)
from strategies.dynamic_multi_timeframe_pivot_trend_breakthrough import (
    DynamicMultiTimeframePivotTrendBreakthroughConfig,
)
from strategies.dynamic_multi_timeframe_pivot_trend_breakthrough.strategy import (
    _WeeklyPivotTracker,
)
from strategies.dynamic_multi_timeframe_pivot_trend_breakthrough.strategy import risk_exit_count


def _bar(bar_type: BarType, high: float, low: float, close: float, day: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=day * 86_400_000_000_000,
        ts_init=day * 86_400_000_000_000,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMultiTimeframePivotTrendBreakthroughConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            factor=2,
            rsi_period=21,
            stop_loss_pct=15.0,
            take_profit_1_pct=3.0,
            take_profit_2_pct=5.0,
            take_profit_3_pct=7.0,
            take_profit_4_pct=10.0,
            warmup_days=60,
        )
        strategy = DynamicMultiTimeframePivotTrendBreakthrough(config)
        self.assertEqual(config.factor, 2)
        self.assertEqual(config.rsi_period, 21)
        self.assertIsInstance(strategy, DynamicMultiTimeframePivotTrendBreakthrough)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicMultiTimeframePivotTrendBreakthroughConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertEqual(
            sorted(
                [
                    config.take_profit_1_pct,
                    config.take_profit_2_pct,
                    config.take_profit_3_pct,
                    config.take_profit_4_pct,
                ],
            ),
            [
                config.take_profit_1_pct,
                config.take_profit_2_pct,
                config.take_profit_3_pct,
                config.take_profit_4_pct,
            ],
        )

    def test_weekly_tracker_exposes_only_completed_week(self) -> None:
        tracker = _WeeklyPivotTracker(factor=2)
        for day, values in enumerate(
            [(110.0, 90.0, 100.0), (120.0, 80.0, 110.0), (115.0, 85.0, 105.0)],
            start=4,
        ):
            self.assertIsNone(tracker.update(_bar(self.bar_type, *values, day)))
        pivot = tracker.update(_bar(self.bar_type, 130.0, 100.0, 120.0, 11))
        self.assertIsNotNone(pivot)
        assert pivot is not None
        pp = (120.0 + 80.0 + 105.0) / 3.0
        self.assertAlmostEqual(pivot.r3, 120.0 + 2.0 * (pp - 80.0))
        self.assertAlmostEqual(pivot.s3, 80.0 - 2.0 * (120.0 - pp))

    def test_risk_exit_preserves_stop_and_four_profit_legs(self) -> None:
        stop_hit, legs = risk_exit_count(106.0, 99.0, 100.0, 15.0, (3.0, 5.0, 7.0, 10.0))
        self.assertFalse(stop_hit)
        self.assertEqual(legs, 2)
        stop_hit, legs = risk_exit_count(112.0, 84.0, 100.0, 15.0, (3.0, 5.0, 7.0, 10.0))
        self.assertTrue(stop_hit)
        self.assertEqual(legs, 0)

    def test_strategy_is_discoverable(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_multi_timeframe_pivot_trend_breakthrough",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DynamicMultiTimeframePivotTrendBreakthroughConfig)

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_multi_timeframe_pivot_trend_breakthrough import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DynamicMultiTimeframePivotTrendBreakthrough
CONFIG_CLS = DynamicMultiTimeframePivotTrendBreakthroughConfig
SIZE_METHOD = "_qty"
SLUG = "dynamic-multi-timeframe-pivot-trend-breakthrough"
LEGACY_NOTIONAL = 1.0
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]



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


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signals=(False, False, False), avg_px_open=100.0,
              record=True):
    calls = []
    position = SimpleNamespace(avg_px_open=avg_px_open) if long and record else None
    state = {"position": position, "long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR, _exit_pending=False,
        _entry_price=None, _completed_take_profit_legs=0,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=15.0, take_profit_1_pct=3.0,
                               take_profit_2_pct=5.0, take_profit_3_pct=7.0, take_profit_4_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        _advance=lambda bar, trade: signals,
        _open_position=lambda: state["position"],
        _has_pending=lambda: state["pending"],
        _take_profit_pcts=Strategy._take_profit_pcts,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
        _partial_close=lambda fraction: calls.append(("partial", fraction)),
        _flatten=lambda: calls.append(("flatten",)),
    )
    for name in ("_latch_exit", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(True, False, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_long_position_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_boundary_uses_actual_average_entry_and_latches():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0, signals=(True, False, False))
    Strategy.on_bar(stub, _market_bar(101.0, 85.01, 90.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(101.0, 85.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(position=None, long=False, pending=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_stop_checked_even_while_take_profit_order_pending():
    stub, calls, _ = _bar_stub(long=True, pending=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 80.0, 82.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_legs_are_partial_closes():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("partial", 0.5)]
    assert stub._completed_take_profit_legs == 2


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_partial_close_is_reduce_only_on_actual_quantity():
    orders = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: round(raw, 2)),
        _open_position=lambda: SimpleNamespace(quantity=4.0),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=orders.append,
        _flatten=lambda: orders.append("flatten"),
    )
    Strategy._partial_close(stub, 0.25)
    assert orders == [{"instrument_id": INSTRUMENT, "order_side": OrderSide.SELL,
                       "quantity": 1.0, "reduce_only": True}]
