from __future__ import annotations

import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.gm_8_adx_dual_moving_average import Gm8AdxDualMovingAverage
from strategies.gm_8_adx_dual_moving_average import Gm8AdxDualMovingAverageConfig
from strategies.gm_8_adx_dual_moving_average.strategy import SignalEngine


class SignalEngineTest(unittest.TestCase):
    def test_manual_adx_preserves_reverse_indexing_and_signed_result(self) -> None:
        engine = SignalEngine(2, 3, 2, 34.0)
        engine.update(10.0, 8.0, 9.0)
        engine.update(9.0, 7.0, 8.0)
        signal = engine.update(8.0, 6.0, 7.0)
        self.assertIsNotNone(signal)
        self.assertAlmostEqual(engine._manual_adx(), 100.0)  # type: ignore[arg-type]

    def test_cross_below_emits_short_and_long_exit(self) -> None:
        engine = SignalEngine(2, 2, 2, 34.0)
        engine.update(11.0, 5.0, 7.0)
        engine.update(9.0, 6.0, 8.0)
        signal = engine.update(8.0, 4.0, 6.0)
        self.assertIsNotNone(signal)
        self.assertEqual(signal.entry, "SHORT")  # type: ignore[union-attr]
        self.assertTrue(signal.exit_long)  # type: ignore[union-attr]
        self.assertFalse(signal.exit_short)  # type: ignore[union-attr]

    def test_cross_exit_does_not_require_adx_threshold(self) -> None:
        engine = SignalEngine(2, 2, 2, 101.0)
        engine.update(11.0, 5.0, 7.0)
        engine.update(9.0, 6.0, 8.0)
        signal = engine.update(8.0, 4.0, 6.0)
        self.assertIsNotNone(signal)
        self.assertIsNone(signal.entry)  # type: ignore[union-attr]
        self.assertTrue(signal.exit_long)  # type: ignore[union-attr]


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = Gm8AdxDualMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.gm_period, 15)
        self.assertEqual(config.second_ema_period, 59)
        self.assertEqual(config.adx_period, 8)
        self.assertEqual(config.adx_threshold, 34.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.warmup_days, 60)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            Gm8AdxDualMovingAverage(
                Gm8AdxDualMovingAverageConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "gm_8_adx_dual_moving_average",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, Gm8AdxDualMovingAverage)
        self.assertIs(descriptor.config_cls, Gm8AdxDualMovingAverageConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.gm_8_adx_dual_moving_average import strategy as _v3_module

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_CLASS = _v3_module.Gm8AdxDualMovingAverage
_V3_CONFIG = _v3_module.Gm8AdxDualMovingAverageConfig


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _v3_event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _v3_pytest.approx(expected, abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())["slug"]


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3_CONFIG(**cfg)


@_v3_pytest.mark.parametrize("overrides", [{"order_fraction": 0.02}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3_CLASS(_v3_config())
    manifest = _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.4 * 1860.175 / 100000)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


_V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
_V3_BAR = _V3BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _v3_bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
                 open_positions=None):
    from strategies.gm_8_adx_dual_moving_average.strategy import BarSignal

    calls = []
    positions = [_V3NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _V3NS(
        id="S-1", instrument=object(),
        config=_V3NS(instrument_id=_V3_INSTRUMENT, bar_type=_V3_BAR, stop_loss_pct=10.0),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: signal if signal is not None else BarSignal(None, False, False),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _V3MethodType(getattr(_V3_CLASS, name), stub))
    return stub, calls, state


def _v3_market_bar(high, low, close):
    return _V3NS(bar_type=_V3_BAR, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close))


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    from nautilus_trader.model.enums import OrderSide
    from strategies.gm_8_adx_dual_moving_average.strategy import BarSignal

    stub, calls, state = _v3_bar_stub(long=True, signal=BarSignal("SHORT", True, False))
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 96.0)
    # Still exposed: the deferred entry must not open.
    _V3_CLASS.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 96.0)
    state["positions"] = []
    _V3_CLASS.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 96.0)


def test_v3_flat_entry_goes_through_managed_entry():
    from nautilus_trader.model.enums import OrderSide
    from strategies.gm_8_adx_dual_moving_average.strategy import BarSignal

    stub, calls, _ = _v3_bar_stub(signal=BarSignal("LONG", False, True))
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_v3_stop_loss_cancels_and_closes_reduce_only_and_latches():
    from strategies.gm_8_adx_dual_moving_average.strategy import BarSignal

    stub, calls, _ = _v3_bar_stub(long=True, signal=BarSignal("SHORT", True, False))
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _v3_bar_stub(short=True, avg_px_open=100.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(109.99, 99.0, 105.0))
    assert calls == []
    _V3_CLASS.on_bar(stub, _v3_market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_restart_rebuilds_stop_from_average_entry():
    # Fresh instance state (no remembered entry) with a live position after restart.
    stub, calls, _ = _v3_bar_stub(long=True, avg_px_open=200.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 181.0, 190.0))
    assert calls == []
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 180.0, 190.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_bar_stub(long=True, open_positions=[])
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    from nautilus_trader.model.enums import OrderSide
    from strategies.gm_8_adx_dual_moving_average.strategy import BarSignal

    stub, calls, _ = _v3_bar_stub(pending=True, signal=BarSignal("LONG", False, True))
    stub._exit_pending = True
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
