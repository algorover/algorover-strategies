from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ma_slope_trailing_reentry.strategy import CloseStopState
from strategies.ma_slope_trailing_reentry.strategy import MaSlopeState
from strategies.ma_slope_trailing_reentry.strategy import MaSlopeTrailingReentry
from strategies.ma_slope_trailing_reentry.strategy import MaSlopeTrailingReentryConfig
from strategies.ma_slope_trailing_reentry.strategy import MaSlopeValue
from strategies.ma_slope_trailing_reentry.strategy import should_enter_long


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> MaSlopeTrailingReentryConfig:
    """Build a source-compatible configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "window_size": 10,
        "ma_length": 150,
        "min_slope": 0.001,
        "trailing_stop_percentage": 2.8,
        "reentry_percentage": 4.2,
        "warmup_days": 7,
    }
    values.update(overrides)
    return MaSlopeTrailingReentryConfig(**values)


class MaSlopeStateTests(unittest.TestCase):
    def test_shifted_sma_slope_matches_source_formula(self) -> None:
        state = MaSlopeState(ma_length=3, window_size=2)
        values = [state.update(close) for close in (1.0, 2.0, 3.0, 4.0, 5.0)]
        self.assertEqual(values[-1], MaSlopeValue(moving_average=4.0, slope=1.0, crossed_below=False))

    def test_cross_under_uses_previous_close_and_previous_sma(self) -> None:
        state = MaSlopeState(ma_length=2, window_size=1)
        for close in (10.0, 10.0, 12.0):
            state.update(close)
        value = state.update(9.0)
        self.assertIsNotNone(value)
        assert value is not None
        self.assertTrue(value.crossed_below)

    def test_invalid_close_is_rejected(self) -> None:
        state = MaSlopeState(ma_length=2, window_size=1)
        with self.assertRaises(ValueError):
            state.update(0.0)


class SourceLifecycleTests(unittest.TestCase):
    def test_stop_is_replaced_and_can_move_down(self) -> None:
        state = CloseStopState(2.8)
        self.assertAlmostEqual(state.update(100.0), 97.2)
        self.assertAlmostEqual(state.update(90.0), 87.48)
        self.assertFalse(state.triggered(87.49))
        self.assertTrue(state.triggered(87.48))

    def test_initial_entry_and_conditional_reentry_preserve_direction(self) -> None:
        value = MaSlopeValue(moving_average=100.0, slope=0.01, crossed_below=False)
        self.assertTrue(
            should_enter_long(
                value,
                close=105.0,
                low=103.0,
                min_slope=0.001,
                stop_loss_occurred=False,
                reentry_percentage=4.2,
            )
        )
        self.assertFalse(
            should_enter_long(
                value,
                close=105.0,
                low=103.0,
                min_slope=0.001,
                stop_loss_occurred=True,
                reentry_percentage=4.2,
            )
        )
        self.assertTrue(
            should_enter_long(
                value,
                close=103.0,
                low=102.0,
                min_slope=0.001,
                stop_loss_occurred=True,
                reentry_percentage=4.2,
            )
        )

    def test_slope_threshold_is_strict(self) -> None:
        value = MaSlopeValue(moving_average=100.0, slope=0.001, crossed_below=False)
        self.assertFalse(
            should_enter_long(
                value,
                close=101.0,
                low=100.5,
                min_slope=0.001,
                stop_loss_occurred=False,
                reentry_percentage=4.2,
            )
        )


class StrategyContractTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = MaSlopeTrailingReentry(make_config())
        self.assertEqual(strategy.config.window_size, 10)
        self.assertEqual(strategy.config.ma_length, 150)
        self.assertEqual(strategy.config.min_slope, 0.001)
        self.assertEqual(strategy.config.trailing_stop_percentage, 2.8)
        self.assertEqual(strategy.config.reentry_percentage, 4.2)

    def test_warmup_must_cover_shifted_average(self) -> None:
        with self.assertRaises(ValueError):
            MaSlopeTrailingReentry(make_config(warmup_days=6))

    def test_order_fraction_cannot_exceed_envelope(self) -> None:
        with self.assertRaises(ValueError):
            MaSlopeTrailingReentry(make_config(order_fraction=1.1))


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ma_slope_trailing_reentry import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MaSlopeTrailingReentry
_CFG = _module.MaSlopeTrailingReentryConfig
_SLUG = "ma-slope-trailing-reentry"
_LEGACY_NOTIONAL = 1.0
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_BAR_TYPE = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None, value=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        indicator=_NS(update=lambda close: value),
        close_stop=_module.CloseStopState(2.8),
        stop_loss_occurred=False, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


_ENTRY = _module.MaSlopeValue(moving_average=90.0, slope=1.0, crossed_below=False)


def test_v3_entry_only_from_flat_and_never_adds():
    stub, calls, _ = _stub(value=_ENTRY)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _stub(long=True, value=_ENTRY)
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls2 if c[0] == "enter"]
    stub3, calls3, _ = _stub(pending=True, value=_ENTRY)
    _CLS._trade(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls3 == []


def test_v3_long_stop_from_avg_fill_latches_and_arms_reentry_band():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, value=_ENTRY)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0))
    assert not [c for c in calls if c[0] in ("cancel", "enter")]
    stub2, calls2, _ = _stub(long=True, avg_px_open=100.0, value=_ENTRY)
    _CLS._trade(stub2, _market_bar(101.0, 100.0 - pct, 100.0 - pct))
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True and stub2.stop_loss_occurred is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0))
    assert ("close", _INSTRUMENT, True) in calls
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, value=_ENTRY)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.stop_loss_occurred = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_source_close_stop_and_cross_under_are_reduce_only():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, value=_ENTRY)
    stub.close_stop.update(100.0)
    _CLS._trade(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("close", _INSTRUMENT, True)] and stub.stop_loss_occurred is True
    cross = _module.MaSlopeValue(moving_average=99.0, slope=1.0, crossed_below=True)
    stub2, calls2, _ = _stub(long=True, avg_px_open=100.0, value=cross)
    _CLS._trade(stub2, _market_bar(101.0, 98.5, 98.5))
    assert calls2 == [("close", _INSTRUMENT, True)]


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
