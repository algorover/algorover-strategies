import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma50_vol_split_pct_bracket_flip import (
    Sma50VolSplitPctBracketFlip,
    Sma50VolSplitPctBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
WARMUP_DAYS = 30
BAR_COUNT = min(3000, WARMUP_DAYS * 288)


def _make_bar(close: float, *, index: int, volume: str = "100.000") -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 300_000_000_000
    spread = max(close * 0.002, 1.0)
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - spread * 0.1:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma50VolSplitPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = Sma50VolSplitPctBracketFlip(config)
        self.assertEqual(strategy.config.ma_length, 50)

    def test_advance_numeric_path(self) -> None:
        strategy = Sma50VolSplitPctBracketFlip(
            Sma50VolSplitPctBracketFlipConfig(
                instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                ma_length=5,
                trend_lookback=3,
            )
        )
        price = 50000.0
        for index in range(BAR_COUNT):
            price += (index % 9 - 4) * 2.0
            long_sig, short_sig = strategy._advance(
                _make_bar(price, index=index, volume=f"{100 + index % 20}.000"),
                trade=False,
            )
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._sma.initialized)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.sma50_vol_split_pct_bracket_flip import strategy as _module
from strategies.sma50_vol_split_pct_bracket_flip.strategy import Sma50VolSplitPctBracketFlip as _Strategy
from strategies.sma50_vol_split_pct_bracket_flip.strategy import Sma50VolSplitPctBracketFlipConfig as _Config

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
        result = _Strategy._qty(stub, price)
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
    assert event["strategy_slug"] == "sma50-vol-split-pct-bracket-flip"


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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'fill_stop_loss_pct': 0.05}, {'fill_stop_loss_pct': 100.0}, {'stop_loss_pct': 0.01}])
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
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
    for name in ('fill_stop_loss_pct', 'stop_loss_pct'):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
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
        id="S-1", config=cfg, instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


# --- exits, latch, restart and reversal behaviour --------------------------------

_BOUND = ('on_bar', '_stop_hit', '_latch_exit', '_has_pending', '_is_flat', '_entry_price', 'on_position_closed')
_ENTRY, _EXIT, _NONE = {'long': True, 'short': False, 'exit_long': False, 'exit_short': False}, {'long': False, 'short': False, 'exit_long': True, 'exit_short': False}, {'long': False, 'short': False, 'exit_long': False, 'exit_short': False}


def _stub(signal=_NONE, **kw):
    stub, calls, state = _base_stub(_BOUND, **kw)
    stub.signal = signal
    stub._signals = lambda *a, **k: stub.signal
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters():
    stub, calls, _ = _stub(_ENTRY)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(_ENTRY, long=True)
    stub.on_bar(_vbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(_ENTRY, pending=True)
    stub.on_bar(_vbar())
    assert not _entries(calls)


def test_exit_signal_closes_reduce_only():
    stub, calls, _ = _stub(_EXIT, long=True)
    stub.on_bar(_vbar())
    assert ("close", True) in calls and not _entries(calls)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(_NONE, long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_long_risk_exit_from_actual_fill_0_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, long=True, avg=100.0)
    stub.on_bar(_vbar(**{'low': 97.01, 'close': 98.0, 'high': 98.5}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'low': 97.0, 'close': 98.0, 'high': 98.5}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_long_risk_exit_from_actual_fill_1_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, long=True, avg=90.0)
    stub.on_bar(_vbar(**{'low': 97.01}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'low': 96.99}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_long_risk_exit_from_actual_fill_2_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, long=True, avg=200.0)
    stub.on_bar(_vbar(**{'low': 194.01, 'close': 196.0, 'high': 196.5}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'low': 194.0, 'close': 196.0, 'high': 196.5}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_risk_exit_from_actual_fill_0_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, short=True, avg=100.0)
    stub.on_bar(_vbar(**{'high': 102.99, 'close': 102.0, 'low': 101.5}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'high': 103.0, 'close': 102.0, 'low': 101.5}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_risk_exit_from_actual_fill_1_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, short=True, avg=110.0)
    stub.on_bar(_vbar(**{'high': 102.99}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'high': 103.01}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub({"long": True, "short": False, "exit_long": False, "exit_short": True}, short=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # flat but pending -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["pending"] = False
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_reversal_to_short_closes_long_first():
    stub, calls, _ = _stub({"long": False, "short": True, "exit_long": True, "exit_short": False}, long=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL


if __name__ == "__main__":
    unittest.main()
