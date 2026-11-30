from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.most_indicator_dual_position_adaptive_strategy import MostIndicatorDualPositionAdaptiveConfig
from strategies.most_indicator_dual_position_adaptive_strategy import MostIndicatorDualPositionAdaptiveStrategy
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import MostLine
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import ZeroLagEma
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import entry_levels
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import risk_exit
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import short_entry_levels


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class IndicatorTest(unittest.TestCase):
    def test_zlema_uses_half_period_lag_before_ema_seed(self) -> None:
        indicator = ZeroLagEma(period=4)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
        self.assertEqual(values[:5], [None, None, None, None, None])
        self.assertEqual(values[5], 6.5)

    def test_most_switches_short_after_average_breaks_prior_long_stop(self) -> None:
        indicator = MostLine(percent=10.0)
        first = indicator.update(100.0)
        second = indicator.update(80.0)
        self.assertEqual(first.direction, 0)
        self.assertEqual(second.direction, -1)
        self.assertTrue(second.crossed_down)
        self.assertAlmostEqual(second.value, 88.0)


class LifecycleTest(unittest.TestCase):
    def test_source_default_long_levels(self) -> None:
        take_profit, stop_loss, second_entry = entry_levels(100.0, 3.4, 0.9)
        self.assertAlmostEqual(take_profit, 101.7)
        self.assertAlmostEqual(stop_loss, 96.6)
        self.assertAlmostEqual(second_entry, 97.4694)

    def test_source_default_short_levels(self) -> None:
        take_profit, stop_loss, second_entry = short_entry_levels(100.0, 3.4, 0.9)
        self.assertAlmostEqual(take_profit, 98.3)
        self.assertAlmostEqual(stop_loss, 103.4)
        self.assertAlmostEqual(second_entry, 102.4694)

    def test_fixed_risk_uses_bar_extremes_for_both_sides(self) -> None:
        self.assertTrue(risk_exit(1, high=101.7, low=99.0, take_profit=101.7, stop_loss=96.6))
        self.assertTrue(risk_exit(-1, high=103.4, low=99.0, take_profit=98.3, stop_loss=103.4))
        self.assertFalse(risk_exit(1, high=101.6, low=96.7, take_profit=101.7, stop_loss=96.6))


class PackageContractTest(unittest.TestCase):
    def test_config_class_preserves_fmz_numeric_defaults(self) -> None:
        config = MostIndicatorDualPositionAdaptiveConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.most_percent_long, 3.4)
        self.assertEqual(config.most_percent_short, 3.4)
        self.assertEqual(config.long_ma_period, 20)
        self.assertEqual(config.short_ma_period, 20)
        self.assertEqual(config.alma_period, 96)
        self.assertEqual(config.vwap_rsi_period, 20)
        self.assertEqual(config.vwap_smoothing_period, 9)
        self.assertEqual(config.first_entry_percent, 51.0)
        self.assertEqual(config.second_entry_allocation_percent, 49.0)
        self.assertEqual(config.second_entry_distance_percent, 0.9)
        self.assertEqual(config.order_fraction, 0.0005)
        self.assertEqual(config.leverage, 2.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.most_indicator_dual_position_adaptive_strategy as package

        self.assertEqual(
            package.__all__,
            [
                "MostIndicatorDualPositionAdaptiveConfig",
                "MostIndicatorDualPositionAdaptiveStrategy",
            ],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("most_indicator_dual_position_adaptive_strategy")
        self.assertIs(descriptor.config_cls, MostIndicatorDualPositionAdaptiveConfig)
        self.assertIs(descriptor.strategy_cls, MostIndicatorDualPositionAdaptiveStrategy)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        config = MostIndicatorDualPositionAdaptiveConfig(**payload["strategy"])
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreater(config.warmup_days, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.most_indicator_dual_position_adaptive_strategy import strategy as _module
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import MostIndicatorDualPositionAdaptiveStrategy as _Strategy
from strategies.most_indicator_dual_position_adaptive_strategy.strategy import MostIndicatorDualPositionAdaptiveConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "most-indicator-dual-position-adaptive-strategy"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.001},
    {'max_total_exposure_fraction': 1.5},
    {'most_percent_long': 0.05},
    {'first_entry_percent': 80.0},
    {'second_entry_allocation_percent': 120.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["most_percent_long"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- legs, exits, latch and reversal -------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.most_indicator_dual_position_adaptive_strategy.strategy import PendingEntry as _Pending

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, side=0, ref=None,
          second=False, main_direction=0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda instrument_id, order_side, quantity: (order_side, quantity)),
        submit_order=lambda order: calls.append(("submit",) + order),
        _exit_pending=False, _deferred_entry=None, _side=side, _reference_price=ref,
        _second_entry_submitted=second, _main_direction=main_direction,
        _previous_low=None, _previous_high=None,
    )
    stub._qty = lambda price, multiplier=1.0: round(multiplier, 4)
    for name in ("_apply_orders", "_risk_exit_hit", "_leg_multiplier", "_submit_entry",
                 "_submit_second_entry", "_submit_market", "_reset_lifecycle", "_close_position",
                 "on_position_closed", "_latch_exit", "_is_flat", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _apply(stub, *, pending=None, high=100.5, low=99.5, close=100.0, long_signal=False, short_signal=False):
    stub._apply_orders(high=high, low=low, close=close,
                       pending=_Pending(pending) if pending else None,
                       long_signal=long_signal, short_signal=short_signal)


def test_flat_delayed_entry_submits_first_leg_multiplier():
    stub, calls, _ = _stub(main_direction=1)
    _apply(stub, pending=1)
    assert calls == [("submit", _Side.BUY, 0.255)]  # 51% halved when the trend agrees
    assert stub._side == 1 and stub._reference_price == 100.0


def test_second_leg_counts_first_leg_and_is_bounded():
    stub, calls, _ = _stub(long=True, side=1, ref=100.0, main_direction=1)
    stub._previous_low = 98.0
    _apply(stub, low=97.0, high=98.0, close=97.5)  # crosses second entry 97.4694 from above
    assert calls == [("submit", _Side.BUY, 0.49)] and stub._second_entry_submitted
    _apply(stub, low=97.0, high=98.0, close=97.5)
    assert len([c for c in calls if c[0] == "submit"]) == 1  # source bound: one add per position


def test_last_allowed_leg_succeeds_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    first = cfg.initial_capital * cfg.leverage * cfg.order_fraction * 0.51
    assert _size_leg(stub, gross=first, multiplier=0.49) is not None
    assert _size_leg(stub, gross=first * 2, multiplier=0.49) is None
    events = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert '"order_sizing_exposure_limit_exceeded"' in events[-1]


def _size_leg(stub, *, gross, multiplier):
    snapshot = _NS(current_equity=stub.config.initial_capital, current_gross_exposure=gross,
                   reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot):
        return _Strategy._qty(stub, 100.0, multiplier)


def test_second_leg_needs_existing_position():
    stub, calls, _ = _stub(side=1, ref=100.0)
    stub._previous_low = 98.0
    _apply(stub, low=97.0, high=98.0, close=97.5)
    assert calls == []


def test_opposite_delayed_entry_closes_first_and_opens_when_flat():
    stub, calls, state = _stub(long=True, side=1, ref=100.0)
    _apply(stub, pending=-1)
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry == (-1, 100.0)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still long -> no entry
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (-1, 100.0)
    state.update(long=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1][:2] == ("submit", _Side.SELL) and stub._side == -1


def test_signal_close_with_opposite_pending_closes_once():
    stub, calls, _ = _stub(long=True, side=1, ref=100.0)
    _apply(stub, pending=-1, short_signal=True)
    assert calls.count(("close", True)) == 1 and stub._deferred_entry == (-1, 100.0)


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(long=True, side=1, ref=100.0)
    _apply(stub, low=96.7, high=100.0)
    assert calls == []
    _apply(stub, low=96.6, high=100.0, pending=1)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending and stub._side == 0
    state.update(long=False, positions=[], pending=True)
    _apply(stub, pending=1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    _apply(stub, pending=1)
    assert not stub._exit_pending and calls[-1][:2] == ("submit", _Side.BUY)


def test_short_take_profit_latches_close():
    stub, calls, _ = _stub(short=True, side=-1, ref=100.0)
    _apply(stub, low=98.3, high=99.0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _apply(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_rebuilds_levels_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _apply(stub, high=200.5, low=193.3, close=199.0)
    assert calls == [] and stub._side == 1 and stub._reference_price == 200.0
    assert stub._second_entry_submitted
    _apply(stub, high=200.5, low=193.2, close=199.0)
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_new_entry():
    stub, calls, _ = _stub(pending=True)
    _apply(stub, pending=1)
    assert calls == []
