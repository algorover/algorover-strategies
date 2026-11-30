import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wma_close_daily_atr_bracket_flip import (
    WmaCloseDailyAtrBracketFlip,
    WmaCloseDailyAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 7_200_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = WmaCloseDailyAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma_length, 28)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        daily_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = WmaCloseDailyAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ma_length=10,
            atr_length=5,
        )
        strategy = WmaCloseDailyAtrBracketFlip(config)
        price = 50000.0
        for index in range(40):
            price += 80.0 if index % 4 == 0 else -40.0
            strategy._advance_daily(_bar(daily_type, price, index // 12))
            strategy._advance_signal(_bar(bar_type, price, index), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.wma_close_daily_atr_bracket_flip import strategy as _module
from strategies.wma_close_daily_atr_bracket_flip.strategy import WmaCloseDailyAtrBracketFlip as _Strategy
from strategies.wma_close_daily_atr_bracket_flip.strategy import WmaCloseDailyAtrBracketFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "wma-close-daily-atr-bracket-flip"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

# --- V3 behaviour: close-then-open flip, ATR stop latch, restart guard --------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _OrderSide

_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
_BAR2H = _BarType.from_str("HYPEUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR2H, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, armed=None, atr=5.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": False}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR2H, daily_bar_type=_BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), instrument=object(),
        config=_NS(instrument_id=_INSTRUMENT, atr_mult=2.0),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _daily_atr=_NS(initialized=atr is not None, value=atr),
        _entry_price=0.0, _stop_price=0.0, _extension_price=0.0, _breakeven_armed=False,
        _exit_pending=False, _deferred_entry=None,
        _advance_signal=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, band: calls.append(("enter", side, price, band)),
    )
    for name in ("_set_brackets", "_bracket_hit", "_clear_brackets", "_recorded_entry",
                 "_latch_exit", "_is_flat", "_band"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    if armed is not None:
        stub._set_brackets(long=armed, entry=100.0, band=10.0)
    return stub, calls, state


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), armed=False)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", _INSTRUMENT, True)]
    state["positions"], state["short"] = [], False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.5, 10.0)


def test_v3_deferred_flip_not_opened_while_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False), armed=False)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False), armed=False)
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"], state2["pending"] = [], True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_v3_atr_stop_latches_reduce_only_close_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), armed=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 90.0, 92.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_rebuilds_atr_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=50.0)
    _Strategy.on_bar(stub, _market_bar(51.0, 49.0, 50.0))
    assert calls == [] and stub._stop_price == _pytest.approx(40.0)
    _Strategy.on_bar(stub, _market_bar(51.0, 40.0, 41.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


@_pytest.mark.parametrize("case", ["no_record", "no_atr"])
def test_v3_restart_without_record_or_atr_is_closed(case):
    if case == "no_record":
        stub, calls, _ = _bar_stub(long=True, open_positions=[])
    else:
        stub, calls, _ = _bar_stub(long=True, atr=None)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(signals=(True, False))
    stub._exit_pending, state["pending"] = True, True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0, 10.0)


if __name__ == "__main__":
    unittest.main()
