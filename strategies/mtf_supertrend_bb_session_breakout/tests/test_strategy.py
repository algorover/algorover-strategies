import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_supertrend_bb_session_breakout import (
    MtfSupertrendBbSessionBreakout,
    MtfSupertrendBbSessionBreakoutConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MtfSupertrendBbSessionBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MtfSupertrendBbSessionBreakout(config)
        self.assertEqual(strategy.config.bb_length, 75)

    def test_pine_supertrend_numeric_path(self) -> None:
        config = MtfSupertrendBbSessionBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            pine_st_ma_length=5,
            pine_st_atr_length=3,
            bb_length=5,
            trend_ma_length=3,
        )
        strategy = MtfSupertrendBbSessionBreakout(config)
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        close = 100.0
        for index in range(20):
            close += 0.4
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.8:.2f}"),
                low=Price.from_str(f"{close - 0.8:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            value = strategy._pine_st.update(bar)
            strategy._slow_st.update(bar)
            strategy._ma21.update_raw(close)
            strategy._closes.append(close)
        self.assertIsNotNone(value)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.mtf_supertrend_bb_session_breakout import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MtfSupertrendBbSessionBreakout
_CFG = _module.MtfSupertrendBbSessionBreakoutConfig
_SLUG = "mtf-supertrend-bb-session-breakout"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    # Scale the budget so the rounded quantity is well above the 0.01 step.
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high, low, close, open_=None, volume=1.0, ts_event=0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]
from collections import deque as _deque  # noqa: E402

_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_BOUND = ("_stop_hit", "_latch_exit", "_reverse_to", "_try_deferred_entry", "_is_in_position",
          "on_position_closed", "on_order_canceled", "_risk_exit", "_advance_chart", "_route_bar")
_IN_SESSION = 10 * 3600 * 1_000_000_000
_FORCE_FLAT = (15 * 3600 + 20 * 60) * 1_000_000_000


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    bar_type = _market_bar(1, 1, 1).bar_type
    cfg = _preset()["strategy"]
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type,
        fast_st_bar_type=None, slow_st_bar_type=None,
        config=_NS(**{**cfg, "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _long_open=long, _short_open=short,
        _fast_st_value=100.0, _slow_st_value=100.0,
        _ma21=_NS(update_raw=lambda v: None, initialized=True, value=100.0),
        _closes=_deque([100.0] * (cfg["bb_length"] - 1), maxlen=cfg["bb_length"]),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _bar(high, low, close, ts=_IN_SESSION):
    return _market_bar(high, low, close, ts_event=ts)


def _go_flat(state):
    state.update(long=False, short=False, positions=[])


def test_v3_breakout_enters_from_flat_both_sides():
    stub, calls, _ = _stub()
    _CLS.on_bar(stub, _bar(131.0, 99.0, 130.0))
    assert _orders(calls) == [("enter", _Side.BUY, 130.0)]
    stub, calls, _ = _stub()
    _CLS.on_bar(stub, _bar(101.0, 69.0, 70.0))
    assert _orders(calls) == [("enter", _Side.SELL, 70.0)]


def test_v3_same_side_or_pending_does_not_add():
    stub, calls, _ = _stub(long=True)
    _CLS.on_bar(stub, _bar(131.0, 99.0, 130.0))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, _ = _stub(pending=True)
    _CLS.on_bar(stub, _bar(131.0, 99.0, 130.0))
    assert calls == []


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, avg_px_open=125.0)
    _CLS.on_bar(stub, _bar(131.0, 124.0, 130.0))
    assert _orders(calls) == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 130.0)
    stub.on_position_closed(None)
    assert not [c for c in calls if c[0] == "enter"]
    _go_flat(state)
    stub.on_position_closed(None)
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 130.0)


def test_v3_force_flat_window_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _CLS.on_bar(stub, _bar(101.0, 99.0, 100.5, ts=_FORCE_FLAT))
    assert _orders(calls) == [("close", _INSTRUMENT, True)]


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _bar(101.0, edge, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_open is False


def test_v3_short_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 + _STOP_PCT) / 100.0
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _bar(edge - 0.01, 99.0, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _bar(edge, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub2, _bar(101.0, 99.0, 100.0))
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _bar(131.0, 99.0, 130.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _bar(131.0, 99.0, 130.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 130.0)


if __name__ == "__main__":
    unittest.main()
