import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ma_deviation_intensity_atr_bracket_flip import (
    MaDeviationIntensityAtrBracketFlip,
    MaDeviationIntensityAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MaDeviationIntensityAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ma1_length=5,
            ma2_length=10,
            atr_length=2,
        )
        self.strategy = MaDeviationIntensityAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ma1_length, 5)

    def test_htf_cross_consumed_on_one_signal_bar(self) -> None:
        self.strategy._ma_cross_long = True
        long_sig, short_sig = self.strategy._advance_signal(
            _bar(self.bar_type, 50100.0, 49900.0, 50000.0, 1),
            trade=True,
        )
        self.assertFalse(long_sig)
        self.assertFalse(short_sig)
        self.assertFalse(self.strategy._ma_cross_long)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            for day in range(5):
                self.strategy._advance_htf(close + day * 50.0)
            close += 100.0 if index % 2 == 0 else -80.0
            self.strategy._advance_signal(
                _bar(self.bar_type, close + 200, close - 200, close, index),
                trade=False,
            )
        long_sig, short_sig = self.strategy._advance_signal(
            _bar(self.bar_type, close + 200, close - 200, close, 40),
            trade=True,
        )
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.ma_deviation_intensity_atr_bracket_flip import strategy as _module
from strategies.ma_deviation_intensity_atr_bracket_flip.strategy import MaDeviationIntensityAtrBracketFlip as _Strategy
from strategies.ma_deviation_intensity_atr_bracket_flip.strategy import MaDeviationIntensityAtrBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "ma-deviation-intensity-atr-bracket-flip"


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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from decimal import Decimal as _Decimal
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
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
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _bind(stub):
    if not getattr(stub, "_bound", False):
        for name in ("_open", "_manage_exit", "_set_brackets", "_clear_brackets", "_reduce_half"):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
        record = stub._enter
        stub._enter = lambda side, price: (record(side, price), True)[1]
        stub._atr = _NS(value=10.0)
        stub.htf_bar_type = "HTF"
        stub._clear_brackets()
        stub._bound = True


def _run(stub, direction, bar=None):
    _bind(stub)
    stub._advance_signal = lambda b, trade: (direction == 1, direction == -1)
    stub.on_bar(bar or _vbar())


def _arm(stub, *, long):
    _bind(stub)
    stub._set_brackets(entry=100.0, long=long)


def _partial_orders(stub, net):
    # Nautilus ``Portfolio.net_position`` returns a signed Decimal, never a Position (EP-579).
    orders = []
    stub.portfolio.net_position = lambda i: _Decimal(net)
    stub.instrument = _NS(make_qty=lambda q, round_down: q)
    stub.order_factory = _NS(market=lambda **kw: kw)
    stub.submit_order = orders.append
    return orders


def test_partial_target_reduces_half_reduce_only():
    stub, calls, _ = _flip_stub(long=True, avg=100.0)
    _arm(stub, long=True)
    orders = _partial_orders(stub, "2")
    _run(stub, 0, _vbar(high=115.0, low=100.0))
    assert calls == [] and orders == [{"instrument_id": _INSTRUMENT, "order_side": _Side.SELL,
                                       "quantity": 1.0, "reduce_only": True}]


def test_short_partial_target_buys_back_half_reduce_only():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _arm(stub, long=False)
    orders = _partial_orders(stub, "-2")
    _run(stub, 0, _vbar(high=100.0, low=85.0))
    assert calls == [] and orders == [{"instrument_id": _INSTRUMENT, "order_side": _Side.BUY,
                                       "quantity": 1.0, "reduce_only": True}]


def test_partial_target_with_zero_net_position_sends_nothing():
    stub, calls, _ = _flip_stub(long=True, avg=100.0)
    _arm(stub, long=True)
    orders = _partial_orders(stub, "0")
    _run(stub, 0, _vbar(high=115.0, low=100.0))
    assert calls == [] and orders == []


def test_flat_signal_enters_and_fixes_atr_brackets():
    stub, calls, _ = _flip_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == pytest.approx(85.0)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _arm(stub, long=False)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_bracket_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _arm(stub, long=True)
    _run(stub, 0, _vbar(low=85.01))
    assert calls == []
    _run(stub, 1, _vbar(low=85.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_bracket():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _arm(stub, long=False)
    _run(stub, 0, _vbar(high=115.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _arm(stub, long=True)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_bracket_state_is_closed():
    # The entry ATR is unknown after a restart, so the position is closed via the latch.
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(high=201.0, low=199.0, close=200.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []
