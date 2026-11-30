from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ma_tracking_stop_loss.strategy import DualMaTrackingStopLoss
from strategies.dual_ma_tracking_stop_loss.strategy import DualMaTrackingStopLossConfig
from strategies.dual_ma_tracking_stop_loss.strategy import _TrendState


class DualMaTrackingStopLossTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        config = DualMaTrackingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_period=10,
            atr_multiplier=3.0,
            change_atr_calculation=True,
        )

        strategy = DualMaTrackingStopLoss(config)

        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertTrue(config.change_atr_calculation)
        self.assertIsNotNone(strategy)

    def test_recursive_bands_emit_alternating_trend_flips(self) -> None:
        state = _TrendState()

        self.assertEqual(state.update(source=100.0, close=100.0, atr=2.0, multiplier=3.0), (False, False))
        self.assertEqual(state.update(source=90.0, close=90.0, atr=2.0, multiplier=3.0), (False, True))
        self.assertEqual(state.update(source=100.0, close=100.0, atr=2.0, multiplier=3.0), (True, False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMaTrackingStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_period=strategy_values["atr_period"],
            atr_multiplier=strategy_values["atr_multiplier"],
            change_atr_calculation=strategy_values["change_atr_calculation"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, config.atr_period)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_ma_tracking_stop_loss", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DualMaTrackingStopLoss)
        self.assertIs(descriptor.config_cls, DualMaTrackingStopLossConfig)


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_ma_tracking_stop_loss import strategy as strategy_module
from strategies.dual_ma_tracking_stop_loss.strategy import DualMaTrackingStopLoss, DualMaTrackingStopLossConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = DualMaTrackingStopLoss._quantity(stub, 100.0)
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
    return DualMaTrackingStopLossConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMaTrackingStopLoss(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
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

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
NONE = (False, False)
LONG = (True, False)
SHORT = (False, True)


def _bar_stub(*, long=False, short=False, pending=False, signals=NONE, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        atr=SimpleNamespace(initialized=True), _update=lambda bar: signals,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_defer_flip'):
        setattr(stub, name, MethodType(getattr(DualMaTrackingStopLoss, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualMaTrackingStopLoss.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualMaTrackingStopLoss.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT)
    DualMaTrackingStopLoss.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualMaTrackingStopLoss.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_long_stop_latches_and_closes_reduce_only():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(100.5, 90.01, 98.0))
    assert calls == []
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(100.5, 90.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(positions=[], long=False)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_while_orders_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(109.99, 99.0, 101.0))
    assert calls == []
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(110.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=LONG)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    DualMaTrackingStopLoss.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 1.5}, {"max_total_exposure_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMaTrackingStopLoss(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
