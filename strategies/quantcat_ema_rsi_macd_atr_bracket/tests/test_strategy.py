import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.quantcat_ema_rsi_macd_atr_bracket import (
    QuantcatEmaRsiMacdAtrBracket,
    QuantcatEmaRsiMacdAtrBracketConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = QuantcatEmaRsiMacdAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = QuantcatEmaRsiMacdAtrBracket(config)
        self.assertEqual(strategy.config.lookback_value, 60)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        daily = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = QuantcatEmaRsiMacdAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            lookback_value=20,
            min_ma=5,
            mid_ma=8,
            max_ma=10,
        )
        strategy = QuantcatEmaRsiMacdAtrBracket(config)
        price = 50000.0
        for index in range(30):
            price += 100.0
            strategy._update_daily_atr(_bar(daily, price, index))
        for index in range(70):
            price += 50.0 if index % 2 == 0 else -30.0
            result = strategy._advance(_bar(bar_type, price, index), trade=False)
            if index < 59:
                self.assertEqual(result, (None, None))
        result = strategy._advance(_bar(bar_type, price, 70), trade=True)
        self.assertIsInstance(result[0], bool)
        self.assertIsInstance(result[1], bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.quantcat_ema_rsi_macd_atr_bracket import strategy as _module
from strategies.quantcat_ema_rsi_macd_atr_bracket.strategy import QuantcatEmaRsiMacdAtrBracket as _Strategy
from strategies.quantcat_ema_rsi_macd_atr_bracket.strategy import QuantcatEmaRsiMacdAtrBracketConfig as _Config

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
    assert event["strategy_slug"] == "quantcat-ema-rsi-macd-atr-bracket"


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
    {'stop_mult': 0.005},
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
    assert definitions["stop_mult"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- ATR brackets, latch, reversal and restart --------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _cstub(*, long=False, short=False, avg=100.0, record=True, pending=False, atr=10.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT", atr_bar_type="ATR",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, _daily_atr_value=atr,
        _long_stop_price=None, _long_target_price=None, _short_stop_price=None, _short_target_price=None,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("on_bar", "_risk_exit_hit", "_rebuild_brackets", "_clear_brackets", "_flip",
                 "on_position_closed", "_latch_exit", "_is_flat", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _run(stub, direction, bar=None):
    stub._advance = lambda b, trade: (direction == 1, direction == -1)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters_and_fixes_atr_bracket():
    stub, calls, _ = _cstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    assert stub._long_stop_price == pytest.approx(94.0)
    assert stub._long_target_price == pytest.approx(122.0)


def test_pending_order_blocks_entry():
    stub, calls, _ = _cstub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _cstub(short=True)
    stub._short_stop_price, stub._short_target_price = 106.0, 78.0
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_bracket_latches_reduce_only_close():
    stub, calls, state = _cstub(long=True)
    stub._long_stop_price, stub._long_target_price = 94.0, 122.0
    _run(stub, 0, _vbar(low=94.01))
    assert calls == []
    _run(stub, 1, _vbar(low=94.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._long_stop_price is None
    state.update(long=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_bracket():
    stub, calls, _ = _cstub(short=True)
    stub._short_stop_price, stub._short_target_price = 106.0, 78.0
    _run(stub, 0, _vbar(high=106.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_bracket_from_avg_px_open_with_current_atr():
    stub, calls, _ = _cstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(high=200.5, low=194.01, close=200.0))
    assert calls == []
    assert stub._long_stop_price == pytest.approx(194.0)
    assert stub._long_target_price == pytest.approx(222.0)
    _run(stub, 0, _vbar(high=200.5, low=194.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_atr_is_closed():
    stub, calls, _ = _cstub(short=True, avg=200.0, atr=0.0)
    _run(stub, 0, _vbar(high=200.5, low=199.5, close=200.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _cstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
