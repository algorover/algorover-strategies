import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_ema_rsi_atr_trail_bracket import (
    MtfEmaRsiAtrTrailBracket,
    MtfEmaRsiAtrTrailBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfEmaRsiAtrTrailBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MtfEmaRsiAtrTrailBracket(config)
        self.assertEqual(strategy.config.ema_short_period, 9)

    def test_advance_synthetic_bars(self):
        config = MtfEmaRsiAtrTrailBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_short_period=3,
            ema_long_period=5,
            rsi_period=5,
            atr_period=5,
            warmup_days=20,
        )
        strategy = MtfEmaRsiAtrTrailBracket(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.4
            strategy._advance_signal(
                Bar(
                    bar_type=bar_type,
                    open=Price.from_str(f"{price:.2f}"),
                    high=Price.from_str(f"{price + 1:.2f}"),
                    low=Price.from_str(f"{price - 1:.2f}"),
                    close=Price.from_str(f"{price + 0.1:.2f}"),
                    volume=Quantity.from_str("2.0"),
                    ts_event=i + 1,
                    ts_init=i + 1,
                ),
                trade=False,
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.mtf_ema_rsi_atr_trail_bracket import strategy as _module
from strategies.mtf_ema_rsi_atr_trail_bracket.strategy import MtfEmaRsiAtrTrailBracket as _Strategy
from strategies.mtf_ema_rsi_atr_trail_bracket.strategy import MtfEmaRsiAtrTrailBracketConfig as _Config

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
    assert event["strategy_slug"] == "mtf-ema-rsi-atr-trail-bracket"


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
    {'leverage': 0.5},
    {'trade_direction': 'Sideways'},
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


# --- trail, latch, restart and reversal ---------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _bstub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=(False, False),
           atr=10.0):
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
        _exit_pending=False, _deferred_entry=None, _entry_submitted=False,
        _trail_stop=0.0, _trail_take_profit=0.0,
        _atr=_NS(initialized=atr is not None, value=atr),
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    stub._advance_signal = lambda bar, trade: state["signal"]
    for name in ("on_bar", "_trail_exit_hit", "_open_or_flip", "_open", "on_position_closed",
                 "_latch_exit", "_is_flat", "_has_pending", "_clear_trail"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 0.5), low=f(close - 0.5), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def test_flat_signal_enters():
    stub, calls, _ = _bstub(signal=(True, False))
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)] and stub._entry_submitted


def test_trail_ratchets_and_close_through_it_latches():
    stub, calls, state = _bstub(long=True)
    stub._entry_submitted = True
    stub.on_bar(_vbar(close=110.0))  # first in-position bar: trail = 110 - 15 = 95
    assert calls == [] and stub._trail_stop == pytest.approx(95.0)
    stub.on_bar(_vbar(close=100.0))  # trail never loosens
    assert calls == [] and stub._trail_stop == pytest.approx(95.0)
    state["signal"] = (True, False)
    stub.on_bar(_vbar(close=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_trail_exit():
    stub, calls, _ = _bstub(short=True)
    stub._entry_submitted = True
    stub._trail_stop = 105.0
    stub.on_bar(_vbar(close=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_seeds_trail_from_avg_px_open():
    stub, calls, _ = _bstub(long=True, avg=200.0)
    stub.on_bar(_vbar(close=185.01))
    assert calls == [] and stub._trail_stop == pytest.approx(185.0)
    stub.on_bar(_vbar(close=185.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_record_or_atr_is_closed():
    stub, calls, _ = _bstub(long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _bstub(long=True, atr=None)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _bstub(short=True, signal=(True, False))
    stub._entry_submitted = True
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_pending_order_blocks_entry():
    stub, calls, _ = _bstub(pending=True, signal=(True, False))
    stub.on_bar(_vbar())
    assert calls == []


def test_signal_bar_equal_to_htf_bar_runs_risk_exit_but_no_entry():
    stub, calls, _ = _bstub(long=True, record=False)
    stub.htf_bar_type = "BT"
    stub._advance_htf = lambda close: None
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _bstub(signal=(True, False))
    stub.htf_bar_type = "BT"
    stub._advance_htf = lambda close: None
    stub.on_bar(_vbar())
    assert calls == []
