from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_atr_trailing_stop import DualAtrTrailingStop
from strategies.dual_atr_trailing_stop import DualAtrTrailingStopConfig
from strategies.dual_atr_trailing_stop.strategy import DualAtrSignalEngine
from strategies.dual_atr_trailing_stop.strategy import PineAtr
from strategies.dual_atr_trailing_stop.strategy import exit_limit_price
from strategies.dual_atr_trailing_stop.strategy import source_close
from strategies.dual_atr_trailing_stop.strategy import update_trail


class PineCalculationTest(unittest.TestCase):
    def test_atr_uses_true_range_and_pine_rma_seed(self) -> None:
        atr = PineAtr(2)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertEqual(atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertEqual(atr.update(13.0, 12.0, 12.5), 1.75)

    def test_trail_preserves_all_recursive_source_branches(self) -> None:
        self.assertEqual(update_trail(100.0, None, 4.0, 1.0, None), 96.0)
        self.assertEqual(update_trail(105.0, 100.0, 4.0, 1.0, 96.0), 101.0)
        self.assertEqual(update_trail(95.0, 105.0, 4.0, 1.0, 101.0), 99.0)
        self.assertEqual(update_trail(90.0, 95.0, 4.0, 1.0, 99.0), 94.0)

    def test_optional_heikin_ashi_source_changes_only_the_close_source(self) -> None:
        self.assertEqual(source_close(10.0, 14.0, 8.0, 12.0, False), 12.0)
        self.assertEqual(source_close(10.0, 14.0, 8.0, 12.0, True), 11.0)

    def test_exit_formula_preserves_fixed_factor_and_same_direction(self) -> None:
        self.assertEqual(exit_limit_price(100.0, 102.0), 232.0)
        self.assertEqual(exit_limit_price(104.0, 102.0), 232.0)


class SignalEngineTest(unittest.TestCase):
    def test_either_trail_can_emit_source_direction(self) -> None:
        engine = DualAtrSignalEngine(1, 1.0, 1, 3.0, False)
        self.assertIsNone(engine.update(100.0, 101.0, 99.0, 100.0).side)
        self.assertEqual(engine.update(94.0, 95.0, 89.0, 90.0).side, "SELL")
        self.assertEqual(engine.update(109.0, 111.0, 104.0, 110.0).side, "BUY")

    def test_slow_atr_warmup_prevents_only_its_early_signal(self) -> None:
        engine = DualAtrSignalEngine(1, 1.0, 3, 2.0, False)
        first = engine.update(100.0, 101.0, 99.0, 100.0)
        self.assertIsNone(first.trail_2)
        self.assertIsNone(first.side)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DualAtrTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.sensitivity_1, 1.0)
        self.assertEqual(config.atr_period_1, 10)
        self.assertEqual(config.sensitivity_2, 2.0)
        self.assertEqual(config.atr_period_2, 20)
        self.assertFalse(config.use_heikin_ashi)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualAtrTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source hourly timeframe"):
            DualAtrTrailingStop(
                DualAtrTrailingStopConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy(
            "dual_atr_trailing_stop", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualAtrTrailingStop)
        self.assertIs(descriptor.config_cls, DualAtrTrailingStopConfig)


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_atr_trailing_stop import strategy as strategy_module
from strategies.dual_atr_trailing_stop.strategy import DualAtrTrailingStop, DualAtrTrailingStopConfig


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
        result = DualAtrTrailingStop._qty(stub, 100.0)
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
    return DualAtrTrailingStopConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualAtrTrailingStop(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0061)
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: SimpleNamespace(side=side),
        _has_pending_orders=lambda: pending,
        _replace_source_exit=lambda bar: calls.append(("source_exit",)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DualAtrTrailingStop, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_cancels_exit_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side="BUY")
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["positions"] = []
    DualAtrTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, side="SELL")
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualAtrTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, side="SELL")
    DualAtrTrailingStop.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    DualAtrTrailingStop.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, side="SELL", avg_px_open=100.0)
    DualAtrTrailingStop.on_bar(stub, _market_bar(100.5, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualAtrTrailingStop.on_bar(stub, _market_bar(104.99, 99.0, 101.0))
    assert calls == [("source_exit",)]
    DualAtrTrailingStop.on_bar(stub, _market_bar(105.0, 99.0, 101.0))
    assert calls[1:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, side="BUY")
    stub._exit_pending = True
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_only_refreshes_reduce_only_source_exit():
    stub, calls, _ = _bar_stub(long=True, side="BUY")
    DualAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("source_exit",)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualAtrTrailingStop(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
