import math
import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.time_atr_tp_short import TimeAtrTpShort, TimeAtrTpShortConfig


def _bar(spec: str, close: float, high: float, low: float, ts_ns: int) -> Bar:
    bar_type = BarType.from_str(spec)
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = TimeAtrTpShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        TimeAtrTpShort(config)

    def test_atr_and_signal_paths(self):
        config = TimeAtrTpShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_length=3,
        )
        strategy = TimeAtrTpShort(config)
        five_m = "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"
        for i in range(20):
            c = 100.0 + math.sin(i / 2.0)
            strategy._update_atr(_bar(five_m, c, c + 1.0, c - 1.0, i + 1))
        dt = datetime(2026, 1, 1, 7, 0, tzinfo=timezone.utc)
        ts = int(dt.timestamp() * 1_000_000_000)
        strategy._on_signal_bar(
            _bar(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                101.0,
                102.0,
                100.0,
                ts,
            ),
            trade=False,
        )
        self.assertGreater(strategy._atr_value, 0.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.time_atr_tp_short import strategy as _module
from strategies.time_atr_tp_short.strategy import TimeAtrTpShort as _Strategy
from strategies.time_atr_tp_short.strategy import TimeAtrTpShortConfig as _Config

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
    assert event["strategy_slug"] == "time-atr-tp-short"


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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy notional_fraction 0.3 -> leverage x order_fraction.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert "notional_fraction" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"
_SEVEN = 1_700_000_000 - (1_700_000_000 % 86400) + 7 * 3600  # 07:00 UTC
_EIGHT = _SEVEN + 3600


def _mbar(high=101.0, low=99.0, close=100.0, ts=_EIGHT):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               ts_event=ts * 1_000_000_000)


def _stub(*, held=False, avg=100.0, record=True, pending=False, atr=2.0):
    calls = []
    live = {"held": held, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if held and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", atr_bar_type="AT", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_pct=5.0, trade_time_hhmm=700),
        portfolio=_NS(is_net_long=lambda i: False and live["held"],
                      is_net_short=lambda i: True and live["held"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _atr_value=atr, _take_profit_price=0.0,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for n in ("_stop_hit", "_latch_exit"):
        setattr(stub, n, _MethodType(getattr(_Strategy, n), stub))
    return stub, calls, live


def _run(stub, bar):
    _Strategy._on_signal_bar(stub, bar, trade=True)


def _adverse(pct, delta=0.0):
    edge = 100.0 - pct + delta if False else 100.0 + pct - delta
    return _mbar(low=edge, high=101.0) if False else _mbar(high=edge, low=99.0)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_scheduled_entry_when_flat_sets_take_profit():
    stub, calls, _ = _stub()
    _run(stub, _mbar(ts=_SEVEN))
    assert _entries(calls) == [("enter", _Side.SELL, 100.0)]
    assert stub._take_profit_price == (98.0)


def test_existing_position_blocks_second_entry():
    stub, calls, _ = _stub(held=True)
    _run(stub, _mbar(ts=_SEVEN))
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, _mbar(ts=_SEVEN))
    assert calls == []


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _stub(held=True)
    stub._take_profit_price = 99.0
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._take_profit_price == 0.0


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(held=True)
    _run(stub, _adverse(5.0, 0.01))
    assert calls == []
    _run(stub, _adverse(5.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(held=False, positions=[], pending=True)
    _run(stub, _mbar(ts=_SEVEN))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(held=True, avg=200.0)
    edge = 190.0 if False else 210.0
    bar = (_mbar(high=201.0, low=edge + 0.5, close=199.0) if False
           else _mbar(high=edge - 0.5, low=199.0, close=201.0))
    _run(stub, bar)
    assert calls == []
    bar = (_mbar(high=201.0, low=edge, close=199.0) if False
           else _mbar(high=edge, low=199.0, close=201.0))
    _run(stub, bar)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(held=True, record=False)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(held=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe", bt))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe", "BT"), ("unsubscribe", "AT")]


if __name__ == "__main__":
    unittest.main()
