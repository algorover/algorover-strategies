import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_range_filter_trend_tracking import (
    DualRangeFilterTrendTracking,
    DualRangeFilterTrendTrackingConfig,
)
from strategies.dual_range_filter_trend_tracking.strategy import (
    _RangeFilterState,
    _protective_exit_triggered,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualRangeFilterTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            range_quantity=2.618,
            range_period=14,
            smooth_range=True,
            smoothing_period=27,
            average_filter_changes=True,
            average_samples=2,
            take_profit_percent=100.0,
            stop_loss_percent=100.0,
        )
        strategy = DualRangeFilterTrendTracking(config)
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertEqual(strategy._filter.range_quantity, 2.618)
        self.assertEqual(config.take_profit_percent, 100.0)
        self.assertEqual(config.stop_loss_percent, 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = DualRangeFilterTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.smoothing_period)

    def test_filter_signals_alternate_direction(self) -> None:
        state = _RangeFilterState(
            range_quantity=1.0,
            range_period=2,
            smooth_range=False,
            smoothing_period=2,
            average_filter_changes=False,
            average_samples=2,
        )
        signals = [
            result
            for close in (100.0, 90.0, 80.0, 120.0, 130.0, 70.0, 60.0, 140.0)
            if (result := state.update(close)) is not None and any(result)
        ]
        self.assertGreaterEqual(len(signals), 2)
        self.assertNotEqual(signals[0], signals[1])
        self.assertTrue(all(long_signal != short_signal for long_signal, short_signal in signals))

    def test_protective_exits_use_strict_source_thresholds(self) -> None:
        common = {
            "average_price": 100.0,
            "take_profit_percent": 10.0,
            "stop_loss_percent": 5.0,
        }
        self.assertFalse(_protective_exit_triggered(close=110.0, is_long=True, **common))
        self.assertTrue(_protective_exit_triggered(close=110.01, is_long=True, **common))
        self.assertFalse(_protective_exit_triggered(close=95.0, is_long=True, **common))
        self.assertTrue(_protective_exit_triggered(close=94.99, is_long=True, **common))
        self.assertFalse(_protective_exit_triggered(close=90.0, is_long=False, **common))
        self.assertTrue(_protective_exit_triggered(close=89.99, is_long=False, **common))
        self.assertFalse(_protective_exit_triggered(close=105.0, is_long=False, **common))
        self.assertTrue(_protective_exit_triggered(close=105.01, is_long=False, **common))

    def test_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "dual_range_filter_trend_tracking",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualRangeFilterTrendTracking)
        self.assertIs(descriptor.config_cls, DualRangeFilterTrendTrackingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_range_filter_trend_tracking import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualRangeFilterTrendTracking


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    return DualRangeFilterTrendTrackingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy fixed 1 ETH at the 1880.095 USDT benchmark-window median daily close.
    assert (strategy.config.initial_capital * strategy.config.leverage
            * strategy.config.order_fraction) == pytest.approx(1880.095)
    # Measured envelope: at least the single-position candidate, raised to the replay peak.
    assert strategy.config.max_total_exposure_fraction >= strategy.config.order_fraction * 1.2
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None, take_profit=100.0, stop_loss=100.0):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "signals": signals, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               take_profit_percent=take_profit, stop_loss_percent=stop_loss),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _filter=SimpleNamespace(update=lambda close: state["signals"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse_to", "_apply_protective_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], pending=True)
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_uses_actual_entry_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, signals=(False, False), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(100.5, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(100.5, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # A reversal signal on a later bar is ignored while the latch is still closing.
    state["signals"] = (False, True)
    CLS.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    state.update(positions=[], long=False, signals=(False, False))
    CLS.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_short_stop_boundary():
    stub, calls, _ = _bar_stub(short=True, signals=(False, False), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(109.99, 99.0, 101.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_protective_exit_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=(False, False), take_profit=5.0)
    CLS.on_bar(stub, _market_bar(106.0, 99.0, 105.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
