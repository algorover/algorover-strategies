from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.price_momentum_tracking_stop_loss.strategy import MomentumState
from strategies.price_momentum_tracking_stop_loss.strategy import PriceMomentumTrackingStopLoss
from strategies.price_momentum_tracking_stop_loss.strategy import PriceMomentumTrackingStopLossConfig
from strategies.price_momentum_tracking_stop_loss.strategy import TrailingStopState
from strategies.price_momentum_tracking_stop_loss.strategy import make_positive_quantity


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


def make_config(**overrides) -> PriceMomentumTrackingStopLossConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "length": 12,
        "trailing_activation_pct": 0.0,
        "trailing_stop_pct": 0.0,
        "warmup_days": 14,
    }
    values.update(overrides)
    return PriceMomentumTrackingStopLossConfig(**values)


class MomentumStateTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = PriceMomentumTrackingStopLoss(make_config())
        self.assertEqual(strategy.config.length, 12)
        self.assertEqual(strategy.config.trailing_activation_pct, 0.0)
        self.assertEqual(strategy.config.trailing_stop_pct, 0.0)

    def test_requires_both_positive_momentum_values_for_long(self) -> None:
        state = MomentumState(2)
        signals = [state.update(value) for value in (10.0, 11.0, 12.0, 14.0)]
        signal = signals[-1]
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.momentum, 3.0)
        self.assertEqual(signal.momentum_change, 1.0)
        self.assertEqual(signal.direction, 1)

    def test_requires_both_negative_momentum_values_for_short(self) -> None:
        state = MomentumState(2)
        signals = [state.update(value) for value in (14.0, 13.0, 12.0, 10.0)]
        signal = signals[-1]
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, -1)

    def test_mixed_momentum_values_cancel_entry_direction(self) -> None:
        state = MomentumState(2)
        signals = [state.update(value) for value in (10.0, 11.0, 15.0, 14.0)]
        signal = signals[-1]
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertGreater(signal.momentum, 0.0)
        self.assertLess(signal.momentum_change, 0.0)
        self.assertEqual(signal.direction, 0)


class TrailingStopStateTests(unittest.TestCase):
    def test_zero_source_distance_disables_trailing_exit(self) -> None:
        state = TrailingStopState(0.0, 0.0)
        self.assertFalse(state.update(1, 100.0, 120.0, 80.0))
        self.assertIsNone(state.extreme)

    def test_long_activation_tracks_high_and_uses_strict_pullback(self) -> None:
        state = TrailingStopState(5.0, 10.0)
        self.assertFalse(state.update(1, 100.0, 105.0, 100.0))
        self.assertIsNone(state.extreme)
        self.assertFalse(state.update(1, 100.0, 110.0, 99.0))
        self.assertEqual(state.extreme, 110.0)
        self.assertTrue(state.update(1, 100.0, 120.0, 107.0))

    def test_short_activation_tracks_low_and_uses_strict_rebound(self) -> None:
        state = TrailingStopState(5.0, 10.0)
        self.assertFalse(state.update(-1, 100.0, 100.0, 95.0))
        self.assertFalse(state.update(-1, 100.0, 98.0, 90.0))
        self.assertTrue(state.update(-1, 100.0, 100.0, 80.0))


class QuantityTests(unittest.TestCase):
    def test_rounded_zero_quantity_is_rejected_before_order_creation(self) -> None:
        instrument_mock = MagicMock()
        instrument_mock.make_qty.return_value = Quantity.from_str("0")
        instrument = cast(Instrument, instrument_mock)
        self.assertIsNone(make_positive_quantity(instrument, 0.0001))
        instrument_mock.make_qty.assert_called_once_with(0.0001, True)

    def test_positive_rounded_quantity_is_preserved(self) -> None:
        instrument_mock = MagicMock()
        expected = Quantity.from_str("0.001")
        instrument_mock.make_qty.return_value = expected
        instrument = cast(Instrument, instrument_mock)
        self.assertIs(make_positive_quantity(instrument, 0.0014), expected)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = PriceMomentumTrackingStopLossConfig(**strategy_values)
        PriceMomentumTrackingStopLoss(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        required = config.bar_type.spec.timedelta * (config.length + 2)
        self.assertGreaterEqual(config.warmup_days * 86400, required.total_seconds())

    def test_local_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy("price_momentum_tracking_stop_loss")
        self.assertIs(descriptor.config_cls, PriceMomentumTrackingStopLossConfig)
        self.assertIs(descriptor.strategy_cls, PriceMomentumTrackingStopLoss)

    def test_invalid_risk_trailing_and_warmup_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PriceMomentumTrackingStopLoss(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            PriceMomentumTrackingStopLoss(make_config(trailing_stop_pct=-0.1))
        with self.assertRaises(ValueError):
            PriceMomentumTrackingStopLoss(make_config(warmup_days=13))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.price_momentum_tracking_stop_loss import strategy as _module
from strategies.price_momentum_tracking_stop_loss.strategy import PriceMomentumTrackingStopLoss as _Strategy
from strategies.price_momentum_tracking_stop_loss.strategy import PriceMomentumTrackingStopLossConfig as _Config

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
        result = _Strategy._entry_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "price-momentum-tracking-stop-loss"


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
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- stop entries, reversal, exits and latch ------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _mstub(*, long=False, short=False, avg=100.0, record=True, pending=False, direction=0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=3.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, signal_bar_type="BT", entry_price=None,
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.5), make_price=lambda v: v),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda o: calls.append(("submit", o)),
        order_factory=_NS(
            stop_market=lambda **kw: ("stop", kw["order_side"], kw["quantity"], kw["trigger_price"], kw.get("reduce_only", False)),
            market=lambda **kw: ("market", kw["order_side"], kw["quantity"])),
        momentum_state=_NS(update=lambda c: _NS(direction=direction) if direction else None),
        trailing_state=_NS(update=lambda *a: False, reset=lambda: None),
        _exit_pending=False, _deferred_entry=None, _queued_stop_entry=None,
        _entry_quantity=lambda price: 7.0,
    )
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar", "_submit_entry",
                 "_submit_reversal_stop", "on_position_closed", "on_order_canceled"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=0)


def test_flat_signal_places_sized_stop_entry_at_source_trigger():
    stub, calls, _ = _mstub(direction=1)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("submit", ("stop", _Side.BUY, 7.0, 101.5, False))]


def test_replacement_entry_waits_for_cancel_confirmation():
    stub, calls, state = _mstub(direction=-1, pending=True)
    stub.on_bar(_vbar())
    assert calls == [("cancel",)] and stub._queued_stop_entry == (-1, 98.5)
    stub.on_order_canceled(_NS(instrument_id=_INSTRUMENT))  # old entry still open
    assert calls == [("cancel",)]
    state["pending"] = False
    stub.on_order_canceled(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("submit", ("stop", _Side.SELL, 7.0, 98.5, False))
    assert stub._queued_stop_entry is None


def test_opposite_signal_places_reduce_only_stop_and_opens_only_when_flat():
    stub, calls, state = _mstub(long=True, direction=-1)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("submit", ("stop", _Side.SELL, 3.0, 98.5, True))]
    assert stub._deferred_entry == (_Side.SELL, 98.5)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still long -> no entry
    assert len(calls) == 2
    stub._deferred_entry = (_Side.SELL, 98.5)
    state.update(long=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("submit", ("market", _Side.SELL, 7.0))


def test_same_side_signal_does_not_add():
    stub, calls, _ = _mstub(long=True, direction=1)
    stub.on_bar(_vbar())
    assert calls == [("cancel",)]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _mstub(long=True, avg=100.0, direction=1)
    stub.on_bar(_vbar(low=90.01))
    assert calls == [("cancel",)]
    calls.clear()
    stub.on_bar(_vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1][0] == "submit"


def test_short_stop_loss():
    stub, calls, _ = _mstub(short=True, avg=100.0)
    stub.on_bar(_vbar(high=110.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _mstub(long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _mstub(long=True, avg=200.0)
    stub.on_bar(_vbar(low=180.5, high=201.0, close=199.0))
    assert calls == [("cancel",)]
    calls.clear()
    stub.on_bar(_vbar(low=180.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]
