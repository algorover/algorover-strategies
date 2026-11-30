import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_cci_overstay_close import RsiCciOverstayClose, RsiCciOverstayCloseConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RsiCciOverstayCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = RsiCciOverstayClose(config)
        self.assertEqual(strategy.config.rsi_length, 30)

    def test_advance_numeric_path(self) -> None:
        config = RsiCciOverstayCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=5,
            rsi_over_length=5,
            cci_length=5,
            ema_trend_length=5,
        )
        strategy = RsiCciOverstayClose(config)
        close = 100.0
        for index in range(25):
            close += 0.5 if index % 2 == 0 else -0.3
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.4:.2f}"),
                low=Price.from_str(f"{close - 0.4:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._rsi.initialized)
        self.assertTrue(strategy._cci.initialized)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_cci_overstay_close import strategy as strategy_module
from strategies.rsi_cci_overstay_close.strategy import RsiCciOverstayClose, RsiCciOverstayCloseConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-cci-overstay-close"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiCciOverstayClose._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiCciOverstayCloseConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiCciOverstayClose(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _state(*, buy=False, sell=False, rsi=50.0, cci=0.0):
    return {"rsi": rsi, "cci": cci, "buy_over": buy, "sell_over": sell}


def _bar_stub(*, long=False, short=False, pending=False, state=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    live = {"positions": positions if open_positions is None else open_positions,
            "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0, rsi_exit_gain=12.0,
                               rsi_exit_loss=8.0, cci_exit_delta=100.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _is_long_open=False, _is_short_open=False,
        _entry_rsi_long=None, _entry_rsi_short=None, _entry_cci_long=None, _entry_cci_short=None,
        _advance=lambda bar, trade: state if state is not None else _state(),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *entry: calls.append(("enter",) + entry),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_clear_long_state", "_clear_short_state"):
        setattr(stub, name, MethodType(getattr(RsiCciOverstayClose, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_opposite_overstay_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _bar_stub(short=True, state=_state(buy=True, rsi=25.0, cci=-150.0))
    stub._is_short_open = True
    stub._entry_rsi_short = 25.0
    stub._entry_cci_short = -150.0
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 25.0, -150.0)
    live["positions"] = []
    RsiCciOverstayClose.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 25.0, -150.0)
    assert stub._deferred_entry is None


def test_deferred_entry_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, state=_state(buy=True))
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    RsiCciOverstayClose.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, live2 = _bar_stub(short=True, state=_state(buy=True))
    RsiCciOverstayClose.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    live2["positions"] = []
    live2["pending"] = True
    RsiCciOverstayClose.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_rsi_delta_exit_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, state=_state(rsi=41.0))
    stub._is_long_open = True
    stub._entry_rsi_long = 50.0
    stub._entry_cci_long = 0.0
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._is_long_open is False and stub._entry_rsi_long is None


def test_stop_loss_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 92.01, 95.0))
    assert calls == []
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    RsiCciOverstayClose.on_bar(stub, _market_bar(107.99, 99.0, 105.0))
    assert calls == []
    RsiCciOverstayClose.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_entry_readings_keeps_average_entry_stop():
    # After a restart no RSI/CCI entry readings exist; the stop is rebuilt from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, state=_state(rsi=10.0), avg_px_open=200.0)
    RsiCciOverstayClose.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == []
    RsiCciOverstayClose.on_bar(stub, _market_bar(201.0, 184.0, 190.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(pending=True, state=_state(buy=True))
    stub._exit_pending = True
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 50.0, 0.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, state=_state(buy=True))
    stub._is_long_open = True
    stub._entry_rsi_long = 50.0
    stub._entry_cci_long = 0.0
    RsiCciOverstayClose.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiCciOverstayClose(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
