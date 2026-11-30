from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.gaussian_channel_trend_following as package
from strategies.gaussian_channel_trend_following.strategy import evaluate_crossing
from strategies.gaussian_channel_trend_following.strategy import GaussianChannelState
from strategies.gaussian_channel_trend_following.strategy import GaussianChannelTrendFollowing
from strategies.gaussian_channel_trend_following.strategy import GaussianChannelTrendFollowingConfig
from strategies.gaussian_channel_trend_following.strategy import RecursiveGaussianFilter
from strategies.gaussian_channel_trend_following.strategy import CrossSignal
from strategies.gaussian_channel_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
STRATEGY = GaussianChannelTrendFollowing


class GaussianChannelTrendFollowingTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = GaussianChannelTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=10000.0,
            order_fraction=0.0075,
        )

        self.assertEqual(config.poles, 4)
        self.assertEqual(config.sampling_period, 144)
        self.assertEqual(config.filtered_true_range_multiplier, 1.414)
        self.assertFalse(config.reduced_lag_mode)
        self.assertFalse(config.fast_response_mode)
        self.assertIsNotNone(GaussianChannelTrendFollowing(config))

    def test_one_pole_recurrence_uses_zero_for_missing_history(self):
        state = RecursiveGaussianFilter(alpha=0.5, poles=1)

        self.assertEqual(state.update(10.0), 5.0)
        self.assertEqual(state.update(14.0), 9.5)

    def test_two_pole_recurrence_matches_source_weights(self):
        state = RecursiveGaussianFilter(alpha=0.5, poles=2)

        self.assertEqual(state.update(8.0), 2.0)
        self.assertEqual(state.update(8.0), 4.0)
        self.assertEqual(state.update(8.0), 5.5)

    def test_channel_uses_hlc3_and_true_range(self):
        state = GaussianChannelState(
            poles=1,
            sampling_period=2,
            filtered_true_range_multiplier=1.0,
            reduced_lag_mode=False,
            fast_response_mode=False,
        )

        channel = state.update(high=12.0, low=8.0, close=10.0)

        self.assertGreater(channel.center, 0.0)
        self.assertAlmostEqual(channel.upper, channel.center * 1.4)
        self.assertAlmostEqual(channel.lower, channel.center * 0.6)

    def test_crossing_uses_previous_and_current_upper_band(self):
        entry = evaluate_crossing(
            previous_close=99.0,
            previous_upper=100.0,
            close=102.0,
            upper=101.0,
        )
        exit_signal = evaluate_crossing(
            previous_close=102.0,
            previous_upper=101.0,
            close=99.0,
            upper=100.0,
        )

        self.assertTrue(entry.enter_long)
        self.assertFalse(entry.exit_long)
        self.assertFalse(exit_signal.enter_long)
        self.assertTrue(exit_signal.exit_long)

    def test_first_bar_cannot_cross(self):
        signal = evaluate_crossing(
            previous_close=None,
            previous_upper=None,
            close=101.0,
            upper=100.0,
        )

        self.assertFalse(signal.enter_long)
        self.assertFalse(signal.exit_long)

    def test_invalid_source_parameters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "poles"):
            GaussianChannelState(
                poles=10,
                sampling_period=144,
                filtered_true_range_multiplier=1.414,
                reduced_lag_mode=False,
                fast_response_mode=False,
            )

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [GaussianChannelTrendFollowingConfig])
        self.assertEqual(strategies, [GaussianChannelTrendFollowing])


# --- Strategy Refactor V3 contract -------------------------------------------------

BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.1,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=10.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = STRATEGY._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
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
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (10.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


def _bar_stub(*, long=False, pending=False, enter=False, exit_=False,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update=lambda bar: CrossSignal(enter_long=enter, exit_long=exit_),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_crossover_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(enter=True)
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_existing_long_blocks_another_entry():
    stub, calls, _ = _bar_stub(long=True, enter=True)
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_source_band_exit_is_reduce_only_and_latched():
    stub, calls, _ = _bar_stub(long=True, exit_=True)
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_long_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    STRATEGY.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, enter=True)
    stub._exit_pending = True
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return GaussianChannelTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy 1 SOL at the benchmark-window median daily close 75.065 on 10000 capital.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0075)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
