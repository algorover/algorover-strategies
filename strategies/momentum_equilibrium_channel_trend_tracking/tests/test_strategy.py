from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.momentum_equilibrium_channel_trend_tracking import MomentumEquilibriumChannelTrendTracking
from strategies.momentum_equilibrium_channel_trend_tracking import MomentumEquilibriumChannelTrendTrackingConfig
from strategies.momentum_equilibrium_channel_trend_tracking.strategy import ExponentialMovingAverage
from strategies.momentum_equilibrium_channel_trend_tracking.strategy import MomentumEquilibriumSignalEngine
from strategies.momentum_equilibrium_channel_trend_tracking.strategy import WilderRma


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_recursive_source_initialization(self) -> None:
        average = ExponentialMovingAverage(period=3)
        self.assertEqual(average.update(10.0), 10.0)
        self.assertEqual(average.update(14.0), 12.0)

    def test_rma_skips_missing_values_and_uses_sma_seed(self) -> None:
        average = WilderRma(period=3)
        self.assertIsNone(average.update(None))
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)


class SignalEngineTest(unittest.TestCase):
    def test_source_long_signal_requires_breakout_dmi_volume_and_ribbon(self) -> None:
        engine = MomentumEquilibriumSignalEngine(
            ribbon_period=2,
            keltner_period=80,
            keltner_multiplier=1.0,
            di_length=1,
            di_trigger_level=10.0,
            trend_filter_enabled=True,
            use_true_range=True,
        )
        engine.update(9.5, 10.0, 9.0, 9.8, 100.0)
        result = engine.update(9.9, 12.0, 9.8, 12.0, 120.0)
        self.assertTrue(result.enter_long)
        self.assertGreater(result.plus_di, result.minus_di)  # type: ignore[arg-type]

    def test_middle_line_is_the_source_position_exit(self) -> None:
        engine = MomentumEquilibriumSignalEngine(
            ribbon_period=2,
            keltner_period=2,
            keltner_multiplier=1.0,
            di_length=1,
            di_trigger_level=1.0,
            trend_filter_enabled=False,
            use_true_range=True,
        )
        engine.update(10.0, 11.0, 9.0, 10.0, 100.0)
        result = engine.update(9.0, 10.0, 7.0, 8.0, 90.0)
        self.assertTrue(result.exit_long)

    def test_disabled_ribbon_filter_does_not_change_other_entry_rules(self) -> None:
        engine = MomentumEquilibriumSignalEngine(
            ribbon_period=2,
            keltner_period=80,
            keltner_multiplier=1.0,
            di_length=1,
            di_trigger_level=10.0,
            trend_filter_enabled=False,
            use_true_range=True,
        )
        engine.update(10.0, 11.0, 9.0, 10.0, 100.0)
        result = engine.update(10.1, 12.3, 10.0, 12.2, 120.0)
        self.assertTrue(result.enter_long)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = MomentumEquilibriumChannelTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertTrue(config.trend_filter_enabled)
        self.assertEqual(config.ribbon_period, 30)
        self.assertTrue(config.use_true_range)
        self.assertEqual(config.keltner_period, 80)
        self.assertEqual(config.keltner_multiplier, 3.0)
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.di_trigger_level, 32.0)
        self.assertEqual(config.take_profit_1_pct, 8.0)
        self.assertEqual(config.take_profit_1_qty_pct, 20.0)
        self.assertEqual(config.take_profit_2_pct, 16.0)
        self.assertEqual(config.take_profit_2_qty_pct, 30.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MomentumEquilibriumChannelTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        self.assertLessEqual(config.take_profit_1_qty_pct + config.take_profit_2_qty_pct, 100.0)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.keltner_period)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            MomentumEquilibriumChannelTrendTracking(
                MomentumEquilibriumChannelTrendTrackingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.momentum_equilibrium_channel_trend_tracking as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [MomentumEquilibriumChannelTrendTrackingConfig])
        self.assertEqual(strategies, [MomentumEquilibriumChannelTrendTracking])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.momentum_equilibrium_channel_trend_tracking import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumEquilibriumChannelTrendTracking
SLUG = "momentum-equilibrium-channel-trend-tracking"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.MomentumEquilibriumChannelTrendTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction == pytest.approx(1.0 * 1860.175 / (100000.0 * 1.0))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(low), close=value(close),
                           volume=value(1.0))


BUY, SELL = (True, False), (False, True)


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_sell_signal_closes_long_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=SELL, pending=True)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    # Resting take-profits do not block the middle-line exit; they are cancelled first.
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=BUY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.01, 98.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(97.0, 98.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(194.5, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(194.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
