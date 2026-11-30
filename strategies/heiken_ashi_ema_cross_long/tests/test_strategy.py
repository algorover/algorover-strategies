import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.heiken_ashi_ema_cross_long import (
    HeikenAshiEmaCrossLong,
    HeikenAshiEmaCrossLongConfig,
)


def _day_bar(open_: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.1f}"),
        high=Price.from_str(f"{max(open_, close) + 200:.1f}"),
        low=Price.from_str(f"{min(open_, close) - 200:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(5000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HeikenAshiEmaCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        HeikenAshiEmaCrossLong(config)

    def test_indicator_path_warms(self):
        config = HeikenAshiEmaCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = HeikenAshiEmaCrossLong(config)
        state = None
        for i in range(150):
            c = 50000.0 + math.sin(i / 6.0) * 3000.0
            o = c - math.cos(i) * 100.0
            state = strategy._advance(_day_bar(o, c, i + 1), trade=False)
        self.assertIsNotNone(state)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.heiken_ashi_ema_cross_long import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.HeikenAshiEmaCrossLong
_CFG = _module.HeikenAshiEmaCrossLongConfig
_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "heiken-ashi-ema-cross-long"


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
    submits = [n for n in _ast.walk(tree) if isinstance(n, _ast.Attribute) and n.attr == "submit_order"]
    assert len(submits) == 1


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_BAR_TYPE = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
_BUY = {"o2": 1.0, "c2": 2.0, "prev_o2": 2.0, "prev_c2": 1.0}
_SELL = {"o2": 2.0, "c2": 1.0, "prev_o2": 1.0, "prev_c2": 2.0}
_NONE = {"o2": 1.0, "c2": 2.0, "prev_o2": 1.0, "prev_c2": 2.0}


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stub(*, long=False, pending=False, state=_NONE, avg_px_open=100.0, open_positions=None,
          stop_price=0.0, submitted=True):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "pending": pending}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR_TYPE, instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _stop_price=stop_price,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or submitted,
    )
    for name in ("_latch_exit", "_rebuild_stop"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, st


def test_v3_entry_arms_source_stop_only_when_submitted():
    stub, calls, _ = _stub(state=_BUY)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    assert stub._stop_price == _pytest.approx(100.0 * (1 - 0.075))
    stub2, _, _ = _stub(state=_BUY, submitted=False)
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert stub2._stop_price == 0.0


def test_v3_stop_hit_cancels_closes_reduce_only_and_latches():
    stub, calls, st = _stub(long=True, stop_price=92.5, state=_BUY)
    _CLS.on_bar(stub, _market_bar(101.0, 92.6, 95.0))
    assert calls == []
    _CLS.on_bar(stub, _market_bar(101.0, 92.5, 95.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0
    # Still exposed: the latch keeps closing and never enters.
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("close", _INSTRUMENT, True)
    st["long"] = False
    st["positions"] = []
    st["pending"] = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == [] and stub._stop_price == _pytest.approx(200.0 * (1 - 0.075))
    _CLS.on_bar(stub, _market_bar(201.0, 185.0, 186.0))
    assert ("close", _INSTRUMENT, True) in calls


def test_v3_restart_without_position_record_closes_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_signal_exit_closes_without_same_bar_entry():
    stub, calls, _ = _stub(long=True, stop_price=50.0, state=_SELL)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)] and stub._stop_price == 0.0


def test_v3_no_add_while_long_or_pending():
    stub, calls, _ = _stub(long=True, stop_price=50.0, state=_BUY)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _stub(pending=True, state=_BUY)
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.0005},
    {"stop_loss_pct": 1.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
