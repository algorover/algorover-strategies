import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.morning_star_ema_breakout_long import (
    MorningStarEmaBreakoutLong,
    MorningStarEmaBreakoutLongConfig,
)
from strategies.morning_star_ema_breakout_long.strategy import OhlcBar, morning_doji_star


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MorningStarEmaBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MorningStarEmaBreakoutLong(config)
        self.assertEqual(strategy.config.ema_length, 45)

    def test_advance_synthetic_bars(self):
        config = MorningStarEmaBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=5,
            stop_lookback=10,
            mfi_period=3,
            warmup_days=10,
        )
        strategy = MorningStarEmaBreakoutLong(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
                close=Price.from_str(f"{price + 0.1:.2f}"),
                volume=Quantity.from_str("10.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)

    def test_morning_doji_star_candle2_precedence(self):
        tol = 0.0009
        c1 = OhlcBar(open=110.0, high=112.0, low=100.0, close=101.0)
        # Red middle doji: Pine allows even when close[1] is not capped by c1 range.
        c2 = OhlcBar(open=105.0, high=105.1, low=104.9, close=104.95)
        c3 = OhlcBar(open=104.0, high=115.0, low=103.0, close=114.0)
        self.assertTrue(morning_doji_star([c1, c2, c3], tol))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.morning_star_ema_breakout_long import strategy as _module
from strategies.morning_star_ema_breakout_long.strategy import MorningStarEmaBreakoutLong as _Strategy
from strategies.morning_star_ema_breakout_long.strategy import MorningStarEmaBreakoutLongConfig as _Config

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
    assert event["strategy_slug"] == "morning-star-ema-breakout-long"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_lookback"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and restart --------------------------------------------------------

from collections import deque as _deque
from types import MethodType as _MethodType

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, avg=100.0, record=True, pending=False, lows=(90.0,)):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _lows=_deque(lows), _stop_price=0.0, _take_profit_price=0.0,
        _trail_active=False, _peak_price=0.0,
    )
    stub._enter = lambda price: calls.append(("enter", price))
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar", "_set_exits",
                 "_refresh_exits", "_exit_hit", "_clear_exits", "_average_entry"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), volume=f(1.0))


def _run(stub, *, entry=False, mfi=False, bar=None):
    stub._advance = lambda b, trade: mfi
    stub._pattern_entry = lambda close: entry
    stub.on_bar(bar or _vbar())


def test_flat_entry_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, entry=True)
    assert calls == [("enter", 100.0)]


def test_long_does_not_add():
    stub, calls, _ = _stub(long=True)
    _run(stub, entry=True)
    assert calls == []


def test_rolling_low_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(long=True, lows=(95.0,))
    _run(stub)
    assert calls == [] and stub._stop_price == 95.0 and stub._take_profit_price == pytest.approx(109.0)
    stub._lows.append(94.0)
    _run(stub, entry=True, bar=_vbar(low=94.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, entry=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, entry=True)
    assert not stub._exit_pending and calls[-1] == ("enter", 100.0)


def test_take_profit_latches_close():
    stub, calls, _ = _stub(long=True)
    _run(stub, bar=_vbar(high=109.5, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_mfi_exit_closes_reduce_only_without_latch():
    stub, calls, _ = _stub(long=True)
    _run(stub, mfi=True)
    assert calls == [("close", True)] and not stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_rebuilds_exits_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, lows=(190.0,))
    _run(stub, bar=_vbar(high=201.0, low=195.0, close=199.0))
    assert calls == [] and stub._take_profit_price == pytest.approx(218.0)
    stub._lows.append(189.0)
    _run(stub, bar=_vbar(high=201.0, low=189.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, entry=True)
    assert calls == []
