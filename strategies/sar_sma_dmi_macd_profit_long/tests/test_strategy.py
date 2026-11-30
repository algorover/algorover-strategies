import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sar_sma_dmi_macd_profit_long import (
    SarSmaDmiMacdProfitLong,
    SarSmaDmiMacdProfitLongConfig,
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = SarSmaDmiMacdProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            sma_length=10,
            dmi_length=5,
            adx_smoothing=5,
            macd_fast=5,
            macd_slow=8,
            macd_signal=3,
        )
        self.strategy = SarSmaDmiMacdProfitLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.target_profit_pct, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 200.0 if index % 3 == 0 else -80.0
            bar = _bar(
                self.bar_type,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 55:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.sar_sma_dmi_macd_profit_long import strategy as _module
from strategies.sar_sma_dmi_macd_profit_long.strategy import SarSmaDmiMacdProfitLong as _Strategy
from strategies.sar_sma_dmi_macd_profit_long.strategy import SarSmaDmiMacdProfitLongConfig as _Config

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
    assert event["strategy_slug"] == "sar-sma-dmi-macd-profit-long"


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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}])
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
    for name in ('stop_loss_pct',):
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


_METHODS = ('on_bar', '_risk_exit_hit', '_latch_exit', '_has_pending')
_ENTRY, _EXIT, _NONE = (True, False), (False, True), None


def _stub(signal=_NONE, **kw):
    stub, calls, state = _base_stub(_METHODS, **kw)
    stub._sig = signal
    stub._advance = lambda bar, trade=True: stub._sig
    stub._in_position, stub._buy_price = kw.get("long", False), 100.0 if kw.get("long", False) else 0.0
    return stub, calls, state


def test_flat_signal_enters_long():
    stub, calls, _ = _stub(_ENTRY)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(_ENTRY, pending=True)
    stub.on_bar(_vbar())
    assert not [c for c in calls if c[0] == "enter"]


def test_long_signal_does_not_add():
    stub, calls, _ = _stub(_ENTRY, long=True)
    stub.on_bar(_vbar())
    assert calls == []


def test_signal_exit_closes_reduce_only():
    stub, calls, _ = _stub(_EXIT, long=True)
    stub.on_bar(_vbar())
    assert ("close", True) in calls and not [c for c in calls if c[0] == "enter"]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(_NONE, long=True, avg=100.0)
    stub.on_bar(_vbar(low=90.01))
    assert calls == []
    stub._sig = _ENTRY
    stub.on_bar(_vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(_NONE, long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(_NONE, long=True, avg=200.0)
    stub.on_bar(_vbar(low=180.5, high=200.5, close=200.0))
    assert calls == []
    stub.on_bar(_vbar(low=180.0, high=200.5, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_target_state_from_avg_px_open():
    stub, calls, _ = _stub(_NONE, long=True, avg=200.0)
    stub._in_position, stub._buy_price = False, 0.0
    stub.on_bar(_vbar(low=199.0, high=200.5, close=200.0))
    assert calls == [] and stub._in_position and stub._buy_price == 200.0


def test_rejected_entry_records_no_state():
    stub, calls, _ = _stub(_ENTRY)
    stub._enter = lambda side, price: False
    stub.on_bar(_vbar())
    assert stub._in_position is False and stub._buy_price == 0.0


def test_unfilled_recorded_entry_is_forgotten():
    stub, calls, _ = _stub(_NONE)
    stub._in_position, stub._buy_price = True, 100.0
    stub.on_bar(_vbar())
    assert stub._in_position is False and stub._buy_price == 0.0
