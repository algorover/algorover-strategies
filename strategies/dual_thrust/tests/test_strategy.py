"""Focused tests for the rolling Dual Thrust breakout strategy."""
import unittest

from strategies.dual_thrust import DualThrust, DualThrustConfig


class PackageExportTests(unittest.TestCase):
    def test_package_exports(self) -> None:
        self.assertEqual(DualThrustConfig.__name__, "DualThrustConfig")
        self.assertTrue(issubclass(DualThrust, object))


# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dual_thrust import strategy as _module
from strategies.dual_thrust.strategy import DualThrust as _Strategy
from strategies.dual_thrust.strategy import DualThrustConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-thrust"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.97}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.8)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
_INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stop_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stop_stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_stop_hit_uses_actual_average_entry_with_scaled_boundaries():
    stub, _, _ = _stop_stub(long=True, avg_px_open=100.0)
    stub.config.stop_loss_pct = 5.0
    assert stub._stop_hit(101.0, 95.01, is_long=True) is False
    assert stub._stop_hit(101.0, 95.0, is_long=True) is True
    stub2, _, _ = _stop_stub(short=True, avg_px_open=100.0)
    stub2.config.stop_loss_pct = 5.0
    assert stub2._stop_hit(104.99, 99.0, is_long=False) is False
    assert stub2._stop_hit(105.0, 99.0, is_long=False) is True
    stub3, _, _ = _stop_stub(long=True, open_positions=[])
    assert stub3._stop_hit(101.0, 99.0, is_long=True) is True


def _ohlc(open_, high, low, close):
    return _NS(bar_type=_BAR, open=_NS(as_double=lambda: open_), high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close))


def _thrust_stub(**kwargs):
    from collections import deque
    stub, calls, state = _stop_stub(**kwargs)
    stub.config.lookback_bars = 2
    stub.config.upper_k = 0.5
    stub.config.lower_k = 0.5
    stub.config.max_hold_bars = 50
    stub.config.allow_short = True
    stub._hold_bars = 0
    # Prior range: max(HH - LC, HC - LL) = max(110 - 95, 105 - 90) = 15.
    stub._bars = deque([_ohlc(100, 110, 90, 95), _ohlc(100, 105, 92, 105)], maxlen=4)
    return stub, calls, state


def test_breakout_enters_with_market_order_only_when_flat():
    stub, calls, _ = _thrust_stub()
    _Strategy.on_bar(stub, _ohlc(100.0, 109.0, 99.0, 108.0))
    assert calls == [("enter", _OrderSide.BUY, 108.0)]
    stub2, calls2, _ = _thrust_stub()
    _Strategy.on_bar(stub2, _ohlc(100.0, 101.0, 91.0, 92.0))
    assert calls2 == [("enter", _OrderSide.SELL, 92.0)]


def test_no_entry_while_pending_or_positioned_and_signal_exit_is_reduce_only():
    stub, calls, _ = _thrust_stub(pending=True)
    _Strategy.on_bar(stub, _ohlc(100.0, 109.0, 99.0, 108.0))
    assert calls == []
    stub2, calls2, _ = _thrust_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub2, _ohlc(100.0, 101.0, 97.0, 92.0))
    assert calls2 == [("close", _INSTRUMENT, True)]


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, state = _thrust_stub(long=True, avg_px_open=100.0)
    stub.config.stop_loss_pct = 5.0
    _Strategy.on_bar(stub, _ohlc(100.0, 101.0, 94.0, 99.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub3, calls3, state3 = _thrust_stub(pending=True)
    stub3._exit_pending = True
    _Strategy.on_bar(stub3, _ohlc(100.0, 109.0, 99.0, 108.0))
    assert not [c for c in calls3 if c[0] == "enter"] and stub3._exit_pending is True
    state3["pending"] = False
    _Strategy.on_bar(stub3, _ohlc(100.0, 112.0, 99.0, 111.0))
    assert stub3._exit_pending is False and calls3[-1] == ("enter", _OrderSide.BUY, 111.0)


def test_max_hold_closes_reduce_only():
    stub, calls, _ = _thrust_stub(short=True, avg_px_open=100.0)
    stub._hold_bars = 49
    _Strategy.on_bar(stub, _ohlc(100.0, 101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
