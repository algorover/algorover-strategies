import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wave_rider_ema_vwap_session_bracket import (
    WaveRiderEmaVwapSessionBracket,
    WaveRiderEmaVwapSessionBracketConfig,
)


def _bar(bar_type: BarType, close: float, ts: int, *, spread: float = 80.0) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 20:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")
        self.config = WaveRiderEmaVwapSessionBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            trend_streak=5,
        )
        self.strategy = WaveRiderEmaVwapSessionBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 40.0 if index % 2 == 0 else -15.0
            result = self.strategy._advance(_bar(self.bar_type, close, index * 180_000_000_000), trade=False)
            if index >= 35:
                self.assertIsNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wave_rider_ema_vwap_session_bracket import strategy as _module
from strategies.wave_rider_ema_vwap_session_bracket.strategy import WaveRiderEmaVwapSessionBracket as _Strategy
from strategies.wave_rider_ema_vwap_session_bracket.strategy import WaveRiderEmaVwapSessionBracketConfig as _Config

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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "wave-rider-ema-vwap-session-bracket"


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


def test_every_self_method_call_is_defined():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    called = {n.func.attr for n in _ast.walk(tree) if isinstance(n, _ast.Call)
              and isinstance(n.func, _ast.Attribute) and isinstance(n.func.value, _ast.Name)
              and n.func.value.id == "self" and n.func.attr.startswith("_")}
    assert called <= set(dir(_Strategy)), called - set(dir(_Strategy))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"session_start_hour": 15, "session_end_hour": 15},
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])




# --- strategy-specific signal hooks -----------------------------------------------
_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _signals(**overrides):
    base = {"close": 100.0, "ema50": 98.0, "buy": False, "sell": False, "long_stack": True,
            "short_stack": True, "uptrend": True, "downtrend": True, "in_session": True,
            "eod_close": False}
    return {**base, **overrides}


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signals=None,
          stop=0.0, take_profit=0.0, side=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signals": signals,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    real = _v3_config()
    cfg = {field: getattr(real, field) for field in _Config.__struct_fields__}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", config=_NS(**cfg),
        instrument=_NS(price_increment=0.01),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=stop, _take_profit_price=take_profit, _break_even_price=0.0,
        _entry_price=100.0 if stop else 0.0, _side=side,
        _advance=lambda *a, **kw: live["signals"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or live.get("accept", True),
    )
    for name in ("_stop_hit", "_take_profit_hit", "_latch_exit", "_is_flat", "_on_flat",
                 "_clear_brackets", "_enter_bracket"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_session_entry_records_ema50_bracket_after_submission():
    stub, calls, _ = _stub(signals=_signals(buy=True))
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]
    assert stub._stop_price == 98.0 and stub._side == _Side.BUY
    assert stub._take_profit_price == pytest.approx(100.0 + 2.0 * stub.config.risk_reward)


def test_rejected_sizing_leaves_no_bracket_state():
    stub, calls, live = _stub(signals=_signals(buy=True))
    live["accept"] = False
    _Strategy.on_bar(stub, _mbar())
    assert stub._stop_price == 0.0 and stub._side is None


def test_ema50_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, stop=98.0, take_profit=110.0, side=_Side.BUY,
                              signals=_signals())
    _Strategy.on_bar(stub, _mbar(low=98.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    live["signals"] = _signals(buy=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signals"] = _signals()
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls) and stub._stop_price == 0.0


def test_short_stop_at_exact_level():
    stub, calls, _ = _stub(short=True, stop=102.0, take_profit=90.0, side=_Side.SELL,
                           signals=_signals())
    _Strategy.on_bar(stub, _mbar(high=101.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=102.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _stub(long=True, signals=_signals())
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False, stop=98.0, take_profit=110.0,
                           side=_Side.BUY, signals=_signals())
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_take_profit_then_signal_defers_entry_until_flat():
    stub, calls, live = _stub(long=True, stop=98.0, take_profit=101.0, side=_Side.BUY,
                              signals=_signals(buy=True))
    _Strategy.on_bar(stub, _mbar(high=101.0))
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still long -> no entry
    assert not _entries(calls)
    _flat(live)
    stub._deferred_entry = (_Side.BUY, 100.0, 98.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)] and stub._stop_price == 98.0


def test_end_of_day_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=98.0, take_profit=110.0, side=_Side.BUY,
                           signals=_signals(eod_close=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signals=_signals(buy=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
