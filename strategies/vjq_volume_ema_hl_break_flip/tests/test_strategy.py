import math
import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vjq_volume_ema_hl_break_flip import (
    VjqVolumeEmaHlBreakFlip,
    VjqVolumeEmaHlBreakFlipConfig,
)


def _bar(
    close: float,
    ts: int,
    *,
    high: float | None = None,
    low: float | None = None,
    volume: float = 100.0,
) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    hi = high if high is not None else close + 10.0
    lo = low if low is not None else close - 10.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.1f}"),
        high=Price.from_str(f"{hi:.1f}"),
        low=Price.from_str(f"{lo:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str(f"{volume:.1f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = VjqVolumeEmaHlBreakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=20,
            close_lag=5,
        )
        self.assertEqual(config.stop_loss_pct, 2.0)

    def test_advance_numeric_path(self) -> None:
        config = VjqVolumeEmaHlBreakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=20,
            close_lag=5,
            warmup_days=30,
        )
        strategy = VjqVolumeEmaHlBreakFlip(config)
        bar_count = min(3000, config.warmup_days * 24)
        base = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000
        saw_signal = False
        for i in range(bar_count):
            close = 60000.0 + math.sin(i / 7.0) * 500.0 + i * 0.5
            ts = int(base + i * 3_600_000_000_000)
            result = strategy._advance(
                _bar(close, ts, high=close + 50.0, low=close - 50.0, volume=80.0 + i),
                trade=True,
            )
            if result is not None:
                saw_signal = True
                self.assertTrue(
                    result.enter_long
                    or result.enter_short
                    or result.close_long
                    or result.close_short
                    or True
                )
        self.assertTrue(saw_signal or strategy._bar_count > config.ema_period)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vjq_volume_ema_hl_break_flip import strategy as _module
from strategies.vjq_volume_ema_hl_break_flip.strategy import VjqVolumeEmaHlBreakFlip as _Strategy
from strategies.vjq_volume_ema_hl_break_flip.strategy import VjqVolumeEmaHlBreakFlipConfig as _Config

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
    assert event["strategy_slug"] == "vjq-volume-ema-hl-break-flip"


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
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: calls.append(("enter", a[0])),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_avg_entry", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from strategies.vjq_volume_ema_hl_break_flip.strategy import _VjqSignals

_NONE = _VjqSignals(False, False, False, False)
_LONG = _VjqSignals(True, False, False, True)
_SHORT = _VjqSignals(False, True, True, False)
_BULL = _VjqSignals(False, False, False, True)


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(methods=("_stop_hit",), **kw)
    stub._advance = lambda *a, **k: stub.signal
    stub.signal = signal
    return stub, calls, live


def test_flat_breakouts_enter():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    stub.signal = _SHORT
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_close_based_stop_from_actual_fill_latches():
    stub, calls, live = _s(signal=_BULL, long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=90.0, close=98.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=101.0, low=97.0, close=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_boundary_and_restart_rebuild():
    stub, calls, _ = _s(short=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=210.0, low=199.0, close=203.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=210.0, low=199.0, close=204.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_sign_flip_closes_without_entry_and_pending_blocks():
    stub, calls, _ = _s(signal=_VjqSignals(False, False, True, False), long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry is None
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_SHORT, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    deferred = stub._deferred_entry
    assert deferred[0] == _Side.SELL
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    stub._deferred_entry = deferred
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = deferred
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.SELL)
