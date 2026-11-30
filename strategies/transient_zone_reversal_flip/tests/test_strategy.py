import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.transient_zone_reversal_flip import (
    TransientZoneReversalFlip,
    TransientZoneReversalFlipConfig,
)


def _hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TransientZoneReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TransientZoneReversalFlip(config)
        self.assertEqual(strategy.config.h_left, 10)

    def test_advance_runs_without_exception(self) -> None:
        strategy = TransientZoneReversalFlip(
            TransientZoneReversalFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                h_left=5,
                body_sma_length=5,
            )
        )
        price = 100.0
        for i in range(20):
            drift = 0.4 if i % 3 == 0 else -0.2
            price += drift
            open_ = price - 0.1
            close = price + 0.1 if drift > 0 else price - 0.1
            high = max(open_, close) + 0.5
            low = min(open_, close) - 0.5
            strategy._advance(_hour_bar(open_, high, low, close, i), trade=False)

    def test_long_signal_at_zone_low_red_candle(self) -> None:
        strategy = TransientZoneReversalFlip(
            TransientZoneReversalFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                h_left=3,
                body_sma_length=3,
                use_body_filter=False,
            )
        )
        for i, (o, h, l, c) in enumerate(
            [
                (100.0, 101.0, 99.0, 100.5),
                (100.5, 101.5, 99.5, 101.0),
                (101.0, 102.0, 100.0, 101.5),
                (101.5, 102.0, 95.0, 96.0),
            ]
        ):
            signals = strategy._advance(_hour_bar(o, h, l, c, i), trade=False)
        self.assertIsNotNone(signals)
        assert signals is not None
        self.assertTrue(signals["long_open"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.transient_zone_reversal_flip import strategy as _module
from strategies.transient_zone_reversal_flip.strategy import TransientZoneReversalFlip as _Strategy
from strategies.transient_zone_reversal_flip.strategy import TransientZoneReversalFlipConfig as _Config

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
    assert event["strategy_slug"] == "transient-zone-reversal-flip"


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
    {"order_fraction": 0.05, "max_total_exposure_fraction": 0.04},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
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
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, restart, reversal and latch behaviour ------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], **extra}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *a: calls.append(("enter", side)),
        unsubscribe_bars=lambda bt: calls.append(("unsubscribe",)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert ("cancel",) in calls and ("close", True) in calls


def test_deferred_entry_opens_only_when_flat_without_pending():
    stub, calls, live = _stub(short=True)
    stub._enter = lambda side, *a: calls.append(("enter", side))
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still open in cache -> no entry
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # flat but pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    stub._exit_pending = True
    _Strategy.on_position_closed(stub, _closed())  # exit latch active -> no entry
    assert not _entries(calls)
    stub._exit_pending = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_latch_keeps_closing_until_flat_and_idle():
    stub, calls, live = _stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending
    live["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and not stub._exit_pending


def test_percent_stop_boundaries_from_actual_fill():
    long_stub, _, _ = _stub(long=True, avg=200.0)
    assert not long_stub._stop_hit(201.0, 200.0 - 2 * _PCT + 0.01, is_long=True)
    assert long_stub._stop_hit(201.0, 200.0 - 2 * _PCT, is_long=True)
    short_stub, _, _ = _stub(short=True, avg=200.0)
    assert not short_stub._stop_hit(200.0 + 2 * _PCT - 0.01, 199.0, is_long=False)
    assert short_stub._stop_hit(200.0 + 2 * _PCT, 199.0, is_long=False)


def test_restart_position_without_record_is_stopped():
    stub, _, _ = _stub(long=True, record=False)
    assert stub._stop_hit(101.0, 99.0, is_long=True)


_LONG, _SHORT, _NONE = {"long_open": True, "short_open": False, "exit_long": False, "exit_short": False}, {"long_open": False, "short_open": True, "exit_long": False, "exit_short": False}, {"long_open": False, "short_open": False, "exit_long": False, "exit_short": False}


def _run(stub, live, bar=None):
    stub._advance = lambda *a, **kw: live["signal"]
    _Strategy.on_bar(stub, bar or _mbar())


def test_flat_signal_enters():
    stub, calls, live = _stub(signal=_LONG)
    _run(stub, live)
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_defers_entry():
    stub, calls, live = _stub(short=True, signal=_LONG)
    _run(stub, live)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub, calls, live = _stub(long=True, signal=_SHORT)
    _run(stub, live)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL


def test_stop_latches_reduce_only_and_blocks_entries():
    stub, calls, live = _stub(long=True, signal=_SHORT)
    _run(stub, live, _mbar(low=100.0 - _PCT ))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._deferred_entry is None
    _flat(live)
    live["pending"] = True
    _run(stub, live)
    assert stub._exit_pending and not _entries(calls)


def test_short_stop_latches():
    stub, calls, live = _stub(short=True, signal=_NONE)
    _run(stub, live, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_record_closes():
    stub, calls, live = _stub(long=True, record=False, signal=_NONE)
    _run(stub, live)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, live = _stub(pending=True, signal=_LONG)
    _run(stub, live)
    assert not _entries(calls)


def test_exit_signal_closes_and_same_bar_reentry_waits_until_flat():
    stub, calls, live = _stub(long=True, signal={"long_open": True, "short_open": False, "exit_long": True, "exit_short": False})
    _run(stub, live)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub, calls, live = _stub(long=True, signal={"long_open": False, "short_open": False, "exit_long": True, "exit_short": False})
    _run(stub, live)
    assert calls == [("close", True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
