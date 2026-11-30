import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_engulfing_trend_bracket_long import (
    MtfEngulfingTrendBracketLong,
    MtfEngulfingTrendBracketLongConfig,
)
from strategies.mtf_engulfing_trend_bracket_long.strategy import _end_of_day, _time_restricted


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.signal = BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = MtfEngulfingTrendBracketLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.signal,
        )
        self.strategy = MtfEngulfingTrendBracketLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward, 2.0)

    def test_advance_numeric_path(self) -> None:
        for index in range(25):
            close = 3000.0 + index * 2.0
            bar = _bar(self.signal, close - 1.0, close + 1.0, close - 2.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            self.assertIsNone(result)
        self.strategy._advance_htf(3010.0)
        self.strategy._advance_htf(3015.0)
        bar = _bar(self.signal, 3010.0, 3020.0, 3005.0, 3018.0, 30)
        result = self.strategy._advance(bar, trade=True)
        self.assertIsInstance(result, bool)

    def test_entry_stop_uses_prior_bar_low(self) -> None:
        self.strategy._advance_htf(100.0)
        self.strategy._advance_htf(101.0)
        bear = _bar(self.signal, 100.5, 100.8, 99.0, 99.5, 1)
        self.strategy._advance(bear, trade=False)
        prev_low = self.strategy._prev.low
        bull = _bar(self.signal, 99.4, 101.2, 98.5, 101.0, 2)
        self.assertTrue(self.strategy._advance(bull, trade=True))
        self.assertEqual(prev_low, 99.0)

    def test_time_restricted_matches_pine(self) -> None:
        self.assertTrue(_time_restricted(9, 30))
        self.assertFalse(_time_restricted(9, 45))
        self.assertTrue(_time_restricted(15, 30))
        self.assertTrue(_time_restricted(16, 30))
        self.assertFalse(_time_restricted(10, 0))

    def test_end_of_day_matches_pine(self) -> None:
        self.assertTrue(_end_of_day(16, 0))
        self.assertFalse(_end_of_day(16, 1))

    def test_refresh_brackets_while_long(self) -> None:
        self.strategy._set_brackets(entry_close=100.0, stop_low=98.0)
        self.strategy._set_brackets(entry_close=102.0, stop_low=99.0)
        self.assertEqual(self.strategy._stop_price, 99.0)
        self.assertEqual(self.strategy._take_profit_price, 108.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.mtf_engulfing_trend_bracket_long import strategy as _module
from strategies.mtf_engulfing_trend_bracket_long.strategy import MtfEngulfingTrendBracketLong as _Strategy
from strategies.mtf_engulfing_trend_bracket_long.strategy import MtfEngulfingTrendBracketLongConfig as _Config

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
        result = _Strategy._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "mtf-engulfing-trend-bracket-long"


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
    {'order_fraction': 0.05},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.03)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- bracket, latch and restart -----------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _bstub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=False):
    from strategies.mtf_engulfing_trend_bracket_long.strategy import _PrevBar

    calls = []
    state = {"long": long, "short": short, "pending": pending, "signal": signal,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT", htf_bar_type="HT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0,
        _prev=_PrevBar(low=98.0, ready=True),
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    stub._advance = lambda bar, trade: state["signal"]
    for name in ("on_bar", "_bracket_hit", "_set_brackets", "_clear_brackets", "_has_pending",
                 "_has_position_record", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=ts)


def test_flat_signal_enters_and_sets_prior_low_bracket():
    stub, calls, _ = _bstub(signal=True)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]
    assert (stub._stop_price, stub._take_profit_price) == (98.0, 104.0)


def test_signal_while_long_refreshes_bracket_without_adding():
    stub, calls, _ = _bstub(long=True, signal=True)
    stub._set_brackets(entry_close=100.0, stop_low=97.0)
    stub.on_bar(_vbar())
    assert calls == [] and stub._stop_price == 98.0


def test_stop_latches_reduce_only_close():
    stub, calls, state = _bstub(long=True)
    stub._set_brackets(entry_close=100.0, stop_low=98.0)
    stub.on_bar(_vbar(low=98.01))
    assert calls == []
    state["signal"] = True
    stub.on_bar(_vbar(low=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_end_of_day_closes_through_latch():
    stub, calls, _ = _bstub(long=True)
    stub._set_brackets(entry_close=100.0, stop_low=98.0)
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    ts = int(datetime(2024, 1, 10, 16, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).timestamp()) * 10**9
    stub.on_bar(_vbar(ts=ts))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_long_without_bracket_state_is_closed():
    stub, calls, _ = _bstub(long=True, avg=200.0)
    stub.on_bar(_vbar(high=200.5, low=199.5, close=200.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _bstub(long=True, record=False)
    stub._set_brackets(entry_close=100.0, stop_low=98.0)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)]


def test_unexpected_short_is_closed():
    stub, calls, _ = _bstub(short=True)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _bstub(pending=True, signal=True)
    stub.on_bar(_vbar())
    assert calls == []
