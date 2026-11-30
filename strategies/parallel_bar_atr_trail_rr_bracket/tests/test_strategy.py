import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.parallel_bar_atr_trail_rr_bracket import (
    ParallelBarAtrTrailRrBracket,
    ParallelBarAtrTrailRrBracketConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, index: int) -> Bar:
    ts = index * 7_200_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ParallelBarAtrTrailRrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = ParallelBarAtrTrailRrBracket(config)
        self.assertEqual(strategy.config.risk_reward, 3.0)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        config = ParallelBarAtrTrailRrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            bar_lookback=5,
            range_sma_length=5,
            atr_length=5,
            warmup_days=30,
        )
        strategy = ParallelBarAtrTrailRrBracket(config)
        bar_count = min(3000, config.warmup_days * 12)
        price = 50000.0
        for index in range(bar_count):
            drift = 50.0 if index % 2 == 0 else -40.0
            price += drift
            o = price - 20.0
            c = price + 20.0
            h = max(o, c) + 100.0
            l = min(o, c) - 100.0
            long_sig, short_sig = strategy._advance(_bar(bar_type, o, h, l, c, index), trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.parallel_bar_atr_trail_rr_bracket import strategy as _module
from strategies.parallel_bar_atr_trail_rr_bracket.strategy import ParallelBarAtrTrailRrBracket as _Strategy
from strategies.parallel_bar_atr_trail_rr_bracket.strategy import ParallelBarAtrTrailRrBracketConfig as _Config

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
    assert event["strategy_slug"] == "parallel-bar-atr-trail-rr-bracket"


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
    {'atr_multiplier': 0.001},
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
    assert definitions["atr_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- trailing stop, latch and restart -----------------------------------------------

from collections import deque as _deque
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _pstub(*, long=False, record=True, pending=False, entered=True):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=100.0)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _trailing_stop=0.0, _take_profit=0.0, _entry_price=0.0, _risk_r=0.0,
        _atr=_NS(value=10.0), _lows=_deque([95.0, 97.0]), _highs=_deque([105.0]),
        _rsi_high=_NS(initialized=False, value=0.0), _rsi_low=_NS(initialized=False, value=0.0),
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), entered)[1]
    for name in ("_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "_clear_trade_state", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _pbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def _prun(stub, signal, bar=None):
    stub._advance = lambda b, trade: (signal, False)
    stub.on_bar(bar or _pbar())


def test_flat_signal_enters_and_seeds_trailing_stop_and_target():
    stub, calls, _ = _pstub()
    _prun(stub, True)
    assert calls == [("enter", _Side.BUY)]
    assert stub._trailing_stop == pytest.approx(85.0)
    assert stub._take_profit == pytest.approx(145.0)


def test_rejected_sizing_does_not_seed_trade_state():
    stub, calls, _ = _pstub(entered=False)
    _prun(stub, True)
    assert calls == [("enter", _Side.BUY)] and stub._trailing_stop == 0.0


def test_pending_order_blocks_entry():
    stub, calls, _ = _pstub(pending=True)
    _prun(stub, True)
    assert calls == []


def test_long_does_not_add():
    stub, calls, _ = _pstub(long=True)
    stub._trailing_stop, stub._take_profit = 85.0, 145.0
    _prun(stub, True)
    assert calls == []


def test_trailing_stop_ratchets_then_latches_reduce_only_close():
    stub, calls, state = _pstub(long=True)
    stub._trailing_stop, stub._take_profit = 80.0, 145.0
    _prun(stub, False, _pbar(low=85.01))
    assert calls == [] and stub._trailing_stop == pytest.approx(85.0)
    _prun(stub, True, _pbar(low=85.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._trailing_stop == 0.0
    state.update(long=False, positions=[], pending=True)
    _prun(stub, True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _prun(stub, True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_take_profit_latches_close():
    stub, calls, _ = _pstub(long=True)
    stub._trailing_stop, stub._take_profit = 85.0, 101.0
    _prun(stub, False, _pbar(high=101.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_rsi_extreme_latches_close():
    stub, calls, _ = _pstub(long=True)
    stub._trailing_stop, stub._take_profit = 85.0, 145.0
    stub._rsi_high = _NS(initialized=True, value=80.0)
    _prun(stub, False)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_trade_state_is_closed():
    stub, calls, _ = _pstub(long=True)
    _prun(stub, False)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _pstub(long=True, record=False)
    stub._trailing_stop, stub._take_profit = 85.0, 145.0
    _prun(stub, False)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
