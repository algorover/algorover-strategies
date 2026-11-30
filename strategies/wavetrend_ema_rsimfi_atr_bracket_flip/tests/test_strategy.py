import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wavetrend_ema_rsimfi_atr_bracket_flip import (
    WavetrendEmaRsimfiAtrBracketFlip,
    WavetrendEmaRsimfiAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 40:.2f}"),
        low=Price.from_str(f"{close - 40:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
        self.config = WavetrendEmaRsimfiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            channel_length=5,
            average_length=5,
            rsimfi_period=5,
            ema_trend_length=8,
            ema_pullback_length=5,
            atr_length=5,
        )
        self.strategy = WavetrendEmaRsimfiAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.enable_atr_exit)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        last = None
        for index in range(80):
            close += 25.0 if index % 3 else -12.0
            last = self.strategy._advance(
                _bar(self.bar_type, close, index * 1_800_000_000_000),
                trade=False,
            )
        self.assertIsNotNone(last)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wavetrend_ema_rsimfi_atr_bracket_flip import strategy as _module
from strategies.wavetrend_ema_rsimfi_atr_bracket_flip.strategy import WavetrendEmaRsimfiAtrBracketFlip as _Strategy
from strategies.wavetrend_ema_rsimfi_atr_bracket_flip.strategy import WavetrendEmaRsimfiAtrBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "wavetrend-ema-rsimfi-atr-bracket-flip"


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
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"enable_atr_exit": False},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: notional_fraction 0.3 of balance at venue leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ():
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- behaviour on completed bars ----------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0, bar_type="BT"):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=bar_type, high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG, _SHORT, _NONE = {"long": True, "short": False}, {"long": False, "short": True}, {"long": False, "short": False}


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE, bracket=0, atr=1.0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal, "atr": atr,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", enable_atr_exit=True, enable_long=True,
                   enable_short=True, atr_stop_factor_long=5.0, atr_profit_factor_long=6.0,
                   atr_stop_factor_short=5.0, atr_profit_factor_short=3.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _bracket_side=bracket, _stop_price=95.0, _take_profit_price=106.0,
        _advance=lambda *a, **kw: live["signal"],
        _in_window=lambda bar: True,
        _current_atr=lambda: live["atr"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *args: calls.append(("enter", *args)),
    )
    for name in ("_bracket_exit", "_bracket_hit", "_set_brackets", "_clear_brackets",
                 "_latch_exit", "_is_flat", "_avg_entry"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.BUY, 100.0, 1.0)]
    stub, calls, _ = _stub(signal=_SHORT)
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.SELL, 100.0, 1.0)]


def test_opposite_signal_while_in_position_does_not_open():
    stub, calls, _ = _stub(short=True, bracket=-1, signal=_LONG)
    stub._stop_price, stub._take_profit_price = 105.0, 97.0
    _Strategy.on_bar(stub, _mbar(high=104.0, low=97.5))
    assert calls == []


def test_long_stop_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, bracket=1)
    _Strategy.on_bar(stub, _mbar(low=95.01, high=105.99))
    assert calls == []
    live["signal"] = _LONG
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_short_take_profit_closes():
    stub, calls, _ = _stub(short=True, bracket=-1)
    stub._stop_price, stub._take_profit_price = 105.0, 97.0
    _Strategy.on_bar(stub, _mbar(high=104.99, low=97.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0, low=97.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, bracket=0, atr=2.0)
    _Strategy.on_bar(stub, _mbar(high=211.0, low=190.01, close=199.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(190.0) and stub._take_profit_price == pytest.approx(212.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_record_or_atr_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _stub(short=True, atr=None)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
