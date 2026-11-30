import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_engulf_rsi_atr_bracket_long import EmaEngulfRsiAtrBracketLong, EmaEngulfRsiAtrBracketLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaEngulfRsiAtrBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.short_ema_length, 300)

    def test_advance_path(self):
        strategy = EmaEngulfRsiAtrBracketLong(
            EmaEngulfRsiAtrBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                short_ema_length=5,
                long_ema_length=8,
                rsi_length=5,
                atr_length=5,
            )
        )
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        prev_close = 50000.0
        for i in range(20):
            px = 50000.0 + i * 80.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px - 20:.1f}"),
                high=Price.from_str(f"{px + 30:.1f}"),
                low=Price.from_str(f"{px - 30:.1f}"),
                close=Price.from_str(f"{px:.1f}"),
                volume=Quantity.from_str("10.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=i >= 10)
            prev_close = px



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from strategies.ema_engulf_rsi_atr_bracket_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaEngulfRsiAtrBracketLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaEngulfRsiAtrBracketLongConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaEngulfRsiAtrBracketLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR_TYPE_V3, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
                           volume=SimpleNamespace(as_double=lambda: 100.0), ts_event=10**19)

BAR_TYPE_V3 = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, signal=False, record=True, stop_price=0.0,
              take_profit=0.0, avg_px_open=100.0, atr=2.0, atr_ready=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"long": long, "positions": positions, "record": record and long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE_V3, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_atr_mult=1.1,
                               take_profit_atr_mult=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            (state["positions"] if state["record"] else []) if "strategy_id" in kw
            else state["positions"])),
        _atr=SimpleNamespace(initialized=atr_ready, value=atr),
        _exit_pending=False, _stop_price=stop_price, _take_profit_price=take_profit,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_latch_exit", "_clear_brackets", "_has_position_record", "_bracket_hit",
                 "_refresh_brackets"):
        setattr(stub, name, MethodType(getattr(EmaEngulfRsiAtrBracketLong, name), stub))
    return stub, calls, state


def test_signal_opens_long_with_atr_brackets_from_close():
    stub, calls, _ = _bar_stub(signal=True)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    assert stub._stop_price == pytest.approx(97.8) and stub._take_profit_price == pytest.approx(104.0)


def test_atr_stop_from_actual_fill_cancels_and_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop_price=97.8, take_profit=104.0, signal=True)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(100.0, 97.8, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_long_without_brackets_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(100.5, 97.9, 98.5))
    assert calls == [] and stub._stop_price == pytest.approx(97.8)
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=100.0)
    EmaEngulfRsiAtrBracketLong.on_bar(stub2, _market_bar(100.5, 97.7, 98.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_long_without_atr_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, atr_ready=False)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False, stop_price=90.0, take_profit=120.0)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, signal=True, stop_price=97.8, take_profit=104.0)
    stub._exit_pending = True
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]
    state["long"] = False
    state["positions"] = []
    stub._has_pending = lambda: True
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    stub._has_pending = lambda: False
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_existing_long_blocks_new_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True, stop_price=90.0, take_profit=120.0)
    EmaEngulfRsiAtrBracketLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_atr_mult": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaEngulfRsiAtrBracketLong(_config(**overrides))
