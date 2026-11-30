from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ssl_wave_trend.strategy import SslWaveTrendConfig
from strategies.ssl_wave_trend.strategy import crossed_over
from strategies.ssl_wave_trend.strategy import crossed_under
from strategies.ssl_wave_trend.strategy import ema_next
from strategies.ssl_wave_trend.strategy import entry_signal
from strategies.ssl_wave_trend.strategy import risk_exit
from strategies.ssl_wave_trend.strategy import ssl_channel_levels
from strategies.ssl_wave_trend.strategy import wave_trend_ci


class HelperTests(unittest.TestCase):
    def test_ema_next_seeds_then_blends(self) -> None:
        first = ema_next(None, 10.0, 3)
        second = ema_next(first, 16.0, 3)
        self.assertEqual(first, 10.0)
        self.assertAlmostEqual(second, 13.0)

    def test_ssl_channel_levels_hysteresis(self) -> None:
        hlv, up, down = ssl_channel_levels(close=110.0, sma_high=100.0, sma_low=90.0, prev_hlv=0)
        self.assertEqual(hlv, 1)
        self.assertEqual(up, 100.0)
        self.assertEqual(down, 90.0)
        hlv, up, down = ssl_channel_levels(close=95.0, sma_high=100.0, sma_low=90.0, prev_hlv=1)
        self.assertEqual(hlv, 1)
        hlv, up, down = ssl_channel_levels(close=80.0, sma_high=100.0, sma_low=90.0, prev_hlv=1)
        self.assertEqual(hlv, -1)
        self.assertEqual(up, 90.0)
        self.assertEqual(down, 100.0)

    def test_wave_trend_ci_and_cross_helpers(self) -> None:
        self.assertEqual(wave_trend_ci(ap=1.0, esa=1.0, d=0.0), 0.0)
        self.assertAlmostEqual(wave_trend_ci(ap=1.015, esa=1.0, d=1.0), 1.0)
        self.assertTrue(crossed_over(1.0, 2.0, 3.0, 2.5))
        self.assertTrue(crossed_under(3.0, 2.0, 1.0, 1.5))
        self.assertFalse(crossed_over(3.0, 2.0, 4.0, 2.5))

    def test_entry_signal_requires_all_gates(self) -> None:
        kwargs = dict(
            ssl_cross_up=True,
            ssl_cross_down=False,
            wt_cross_up=True,
            wt_cross_down=False,
            hybrid_bull=True,
            hybrid_bear=False,
            candle_height_ok=True,
            inside_keltner=True,
            tp_valid_long=True,
            tp_valid_short=True,
            allow_long=True,
            allow_short=True,
        )
        self.assertEqual(entry_signal(**kwargs), "LONG")
        kwargs["inside_keltner"] = False
        self.assertIsNone(entry_signal(**kwargs))

    def test_risk_exit_long_and_short(self) -> None:
        self.assertTrue(
            risk_exit(
                close=90.0,
                entry=100.0,
                is_long=True,
                stop_distance=5.0,
                take_profit_distance=10.0,
            )
        )
        self.assertTrue(
            risk_exit(
                close=115.0,
                entry=100.0,
                is_long=True,
                stop_distance=5.0,
                take_profit_distance=10.0,
            )
        )
        self.assertTrue(
            risk_exit(
                close=110.0,
                entry=100.0,
                is_long=False,
                stop_distance=5.0,
                take_profit_distance=10.0,
            )
        )

    def test_strategy_rejects_invalid_fraction(self) -> None:
        from strategies.ssl_wave_trend.strategy import SslWaveTrend

        config = SslWaveTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            order_fraction=1.5,
        )
        with self.assertRaises(ValueError):
            SslWaveTrend(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.ssl_wave_trend import strategy as _module
from strategies.ssl_wave_trend.strategy import SslWaveTrend as _Strategy
from strategies.ssl_wave_trend.strategy import SslWaveTrendConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._position_quantity(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ssl-wave-trend"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping (see the order_fraction description in the manifest).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('atr_stop_mult',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.1, low=99.9, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg,
        instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_ENTRY = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_BOUND = ('on_bar', '_latch_exit', '_has_pending', '_has_pending_orders', '_is_flat', '_average_entry_price',
          '_reset_trade_state')
_STATE = {"ssl_up": 1.0, "ssl_down": 1.0, "wt1": 0.0, "wt2": 0.0, "hybrid": 100.0, "range_ema": 1.0,
          "keltner_ema": 100.0, "keltner_atr": 5.0, "trend_ema": 100.0, "atr": 1.0}


def _stub(direction=None, **kw):
    stub, calls, st = _base_stub(_BOUND, **kw)
    stub._current_state = lambda: dict(_STATE)
    stub._update_indicators = lambda bar: None
    stub._stop_distance = stub._take_profit_distance = stub._entry_price = 0.0
    stub._enter = lambda side, *a: calls.append(("enter", side))
    stub.direction = direction
    return stub, calls, st


def _run(stub, **bar):
    with _patch.object(_module, "entry_signal", lambda **k: stub.direction):
        stub.on_bar(_vbar(**bar))


def test_flat_signal_enters():
    stub, calls, _ = _stub("LONG")
    _run(stub)
    assert calls == [("enter", _Side.BUY)]


def test_open_position_does_not_add():
    stub, calls, _ = _stub("LONG", long=True)
    _run(stub)
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub("SHORT", pending=True)
    _run(stub)
    assert not _entries(calls)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(None, long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@pytest.mark.parametrize("side,ok,hit", [
    ("long", 98.01, 98.0), ("long", 104.99, 105.0), ("short", 101.99, 102.0), ("short", 95.01, 95.0),
])
def test_atr_exit_from_actual_fill_latches_until_flat(side, ok, hit):
    # Default atr_stop_mult 2.0 x ATR 1.0, risk_reward 2.5, measured from avg_px_open 100.
    stub, calls, state = _stub(None, **{side: True})
    _run(stub, close=ok)
    assert calls == []
    stub.direction = "LONG"
    _run(stub, close=hit)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)

if __name__ == "__main__":
    unittest.main()
