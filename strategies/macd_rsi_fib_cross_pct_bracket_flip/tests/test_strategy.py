import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_rsi_fib_cross_pct_bracket_flip import (
    MacdRsiFibCrossPctBracketFlip,
    MacdRsiFibCrossPctBracketFlipConfig,
)


class MacdRsiFibCrossPctBracketFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = MacdRsiFibCrossPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = MacdRsiFibCrossPctBracketFlip(self.config)

    def test_rescaled_defaults(self) -> None:
        self.assertEqual(self.config.macd_fast_length, 90)
        self.assertEqual(self.config.macd_slow_length, 180)
        self.assertEqual(self.config.fib_lookback, 228)

    def test_advance_runs_without_error(self) -> None:
        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity

        bar_type = self.config.bar_type
        for i in range(30):
            px = 100.0 + i * 0.1
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.2f}"),
                high=Price.from_str(f"{px + 0.5:.2f}"),
                low=Price.from_str(f"{px - 0.5:.2f}"),
                close=Price.from_str(f"{px:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=i,
                ts_init=i,
            )
            long_sig, short_sig = self.strategy._advance(bar, trade=True)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_rsi_fib_cross_pct_bracket_flip import strategy as _module
from strategies.macd_rsi_fib_cross_pct_bracket_flip.strategy import MacdRsiFibCrossPctBracketFlip as _Strategy
from strategies.macd_rsi_fib_cross_pct_bracket_flip.strategy import MacdRsiFibCrossPctBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "macd-rsi-fib-cross-pct-bracket-flip"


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
    {'long_stop_pct': 0.05},
    {'short_stop_pct': 100.0},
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- brackets, latch and restart ----------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _bstub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, _stop_price=0.0, _take_profit_price=0.0,
    )
    stub._enter = lambda side, price, *a: (calls.append(("enter", side)), True)[1]
    for name in ('_risk_exit_hit', '_latch_exit', '_is_flat', '_has_pending', 'on_bar', '_open', '_arm_brackets', '_bracket_hit', '_clear_brackets', 'on_position_closed'):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    stub._advance = lambda b, trade: (direction == 1, direction == -1)
    stub.on_bar(bar or _vbar())


def _arm(stub, *, long):
    stub._arm_brackets(long=long, entry=100.0)


def test_flat_signal_enters_and_fixes_brackets():
    stub, calls, _ = _bstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == pytest.approx(97.5)


def test_pending_order_blocks_entry():
    stub, calls, _ = _bstub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_stop_bracket_latches_reduce_only_close():
    stub, calls, state = _bstub(long=True, avg=100.0)
    _arm(stub, long=True)
    _run(stub, 0, _vbar(low=97.51))
    assert calls == []
    _run(stub, 1, _vbar(low=97.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)

def test_short_stop_bracket():
    stub, calls, _ = _bstub(short=True, avg=100.0)
    _arm(stub, long=False)
    _run(stub, 0, _vbar(high=102.5, low=99.9))
    assert calls == [("cancel",), ("close", True)]

def test_opposite_signal_while_in_position_does_not_open():
    stub, calls, _ = _bstub(short=True)
    _arm(stub, long=False)
    _run(stub, 1)
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _bstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_rebuilds_brackets_from_avg_px_open():
    stub, calls, _ = _bstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(high=200.5, low=195.01, close=200.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(195.0)
    _run(stub, 0, _vbar(high=200.5, low=195.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]
