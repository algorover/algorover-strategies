from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hull_lsma_trend_following.strategy import HullLsmaSignal
from strategies.hull_lsma_trend_following.strategy import HullLsmaTrendFollowingConfig
from strategies.hull_lsma_trend_following.strategy import hull_moving_average
from strategies.hull_lsma_trend_following.strategy import least_squares_moving_average
from strategies.hull_lsma_trend_following.strategy import percentage_exit_reason
from strategies.hull_lsma_trend_following.strategy import weighted_moving_average
from strategies.hull_lsma_trend_following.strategy import HullLsmaTrendFollowing
from strategies.hull_lsma_trend_following import strategy as strategy_module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")


class IndicatorTest(unittest.TestCase):
    def test_weighted_average_gives_newest_value_highest_weight(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_hull_average_requires_complete_nested_windows(self) -> None:
        self.assertIsNone(hull_moving_average([1.0] * 60, 55))
        self.assertEqual(hull_moving_average([1.0] * 61, 55), 1.0)

    def test_lsma_returns_regression_endpoint_and_supports_offset(self) -> None:
        values = [1.0, 3.0, 5.0, 7.0]
        self.assertEqual(least_squares_moving_average(values, 4), 7.0)
        self.assertEqual(least_squares_moving_average(values, 4, 1), 5.0)


class SignalTest(unittest.TestCase):
    def test_fmz_numeric_defaults_are_constructible_explicitly(self) -> None:
        signal = HullLsmaSignal(
            hull_length=55,
            hull_length_multiplier=1.0,
            lsma_length=25,
            lsma_offset=0,
        )
        self.assertEqual(signal.hull_length, 55)
        self.assertEqual(signal.lsma_length, 25)

    def test_falling_hull_and_upward_lsma_cross_emits_long(self) -> None:
        signal = HullLsmaSignal(
            hull_length=3,
            hull_length_multiplier=1.0,
            lsma_length=2,
            lsma_offset=0,
        )
        with (
            patch(
                "strategies.hull_lsma_trend_following.strategy.hull_moving_average",
                side_effect=[10.0, 9.0, 8.0],
            ),
            patch(
                "strategies.hull_lsma_trend_following.strategy.least_squares_moving_average",
                side_effect=[9.0, 9.0, 9.0],
            ),
        ):
            self.assertIsNone(signal.update(1.0))
            self.assertIsNone(signal.update(1.0))
            self.assertEqual(signal.update(1.0), "LONG")

    def test_rising_hull_and_downward_lsma_cross_emits_short(self) -> None:
        signal = HullLsmaSignal(
            hull_length=3,
            hull_length_multiplier=1.0,
            lsma_length=2,
            lsma_offset=0,
        )
        with (
            patch(
                "strategies.hull_lsma_trend_following.strategy.hull_moving_average",
                side_effect=[8.0, 9.0, 10.0],
            ),
            patch(
                "strategies.hull_lsma_trend_following.strategy.least_squares_moving_average",
                side_effect=[11.0, 9.0, 9.0],
            ),
        ):
            self.assertIsNone(signal.update(1.0))
            self.assertIsNone(signal.update(1.0))
            self.assertEqual(signal.update(1.0), "SHORT")

    def test_long_stop_uses_close_while_target_uses_bar_extreme(self) -> None:
        self.assertEqual(
            percentage_exit_reason(
                side="LONG",
                entry_price=100.0,
                high=200.0,
                low=99.0,
                close=100.0,
                take_profit_pct=100.0,
                stop_loss_pct=999.0,
            ),
            "TAKE_PROFIT",
        )
        self.assertIsNone(
            percentage_exit_reason(
                side="LONG",
                entry_price=100.0,
                high=101.0,
                low=0.0,
                close=100.0,
                take_profit_pct=100.0,
                stop_loss_pct=999.0,
            ),
        )


class PresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        config = HullLsmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.bar_type.spec.timedelta.total_seconds(), 180.0)
        self.assertGreaterEqual(config.warmup_days * 86400, 61 * 180)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = HullLsmaTrendFollowing._qty(stub, 10.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=10.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(1000.0 * 1.0 * 0.075065 / (10.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hull-lsma-trend-following"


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


class _Signal:
    def __init__(self, side):
        self.side = side

    def update(self, close):
        return self.side


def _bar_stub(*, long=False, short=False, pending=False, signal=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), signal=_Signal(signal),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, take_profit_pct=100.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda side, price: calls.append(("open", side, price)),
    )
    for name in ("_process_bar", "_exit_if_required", "_entry_price", "_latch_exit",
                 "_is_flat", "_enter"):
        setattr(stub, name, MethodType(getattr(HullLsmaTrendFollowing, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close))


def test_flat_signal_opens_directly_and_same_side_is_ignored():
    stub, calls, _ = _bar_stub(signal="LONG")
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("open", "LONG", 100.0)]
    same, same_calls, _ = _bar_stub(long=True, signal="LONG")
    HullLsmaTrendFollowing.on_bar(same, _market_bar(101.0, 99.0, 100.0))
    assert same_calls == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal="LONG")
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("LONG", 100.0)
    state.update(positions=[], short=False)
    HullLsmaTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("open", "LONG", 100.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal="LONG")
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    HullLsmaTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "open"]
    stub2, calls2, state2 = _bar_stub(short=True, signal="LONG")
    HullLsmaTrendFollowing.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], short=False, pending=True)
    HullLsmaTrendFollowing.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "open"]


def test_close_confirmed_stop_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 80.0, 95.0))
    assert calls == []
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 80.0, 94.99))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    HullLsmaTrendFollowing.on_bar(short, _market_bar(120.0, 99.0, 105.0))
    assert short_calls == []
    HullLsmaTrendFollowing.on_bar(short, _market_bar(120.0, 99.0, 105.01))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_exit_does_not_reverse_on_opposite_signal():
    stub, calls, _ = _bar_stub(long=True, signal="SHORT", avg_px_open=100.0)
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 80.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_cached_average_entry():
    # No local entry state: the recovered short is still protected from avg_px_open.
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(215.0, 199.0, 211.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal="LONG")
    stub._exit_pending = True
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "open"]
    state["pending"] = False
    HullLsmaTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("open", "LONG", 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HullLsmaTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 999.0},
    {"take_profit_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HullLsmaTrendFollowing(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HullLsmaTrendFollowing(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy 1.0 SOL at the 75.065 USDT benchmark-window median close.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction \
        == pytest.approx(1.0 * 75.065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
