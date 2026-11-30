from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma_btc_killer.strategy import AlternatingConditionState
from strategies.sma_btc_killer.strategy import MasanakamuraAdx
from strategies.sma_btc_killer.strategy import SmaBtcKillerConfig
from strategies.sma_btc_killer.strategy import source_entry_signals


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = SmaBtcKillerConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"
            ),
            sma_length_1=14,
            sma_length_2=28,
            sma_length_3=55,
            adx_length=29,
            adx_threshold=21.0,
            cloud_length=11,
            pivot_period=18,
            atr_factor=5.0,
            atr_period=6,
        )
        self.assertEqual(
            (
                config.sma_length_1,
                config.sma_length_2,
                config.sma_length_3,
                config.adx_length,
                config.adx_threshold,
                config.cloud_length,
                config.pivot_period,
                config.atr_factor,
                config.atr_period,
            ),
            (14, 28, 55, 29, 21.0, 11, 18, 5.0, 6),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = SmaBtcKillerConfig(
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.sma_length_1, config.sma_length_2)
        self.assertLess(config.sma_length_2, config.sma_length_3)
        self.assertGreaterEqual(config.warmup_days * 12, config.sma_length_3)


class SourceSignalTest(unittest.TestCase):
    def test_entries_preserve_direction_and_strict_boundaries(self) -> None:
        long_entry, short_entry = source_entry_signals(
            close=110.0,
            sma_values=(109.0, 108.0, 107.0),
            di_plus=30.0,
            di_minus=10.0,
            adx=22.0,
            adx_threshold=21.0,
            cloud_rising=True,
            cloud_falling=False,
        )
        self.assertTrue(long_entry)
        self.assertFalse(short_entry)
        long_entry, short_entry = source_entry_signals(
            close=90.0,
            sma_values=(91.0, 92.0, 93.0),
            di_plus=10.0,
            di_minus=30.0,
            adx=22.0,
            adx_threshold=21.0,
            cloud_rising=False,
            cloud_falling=True,
        )
        self.assertFalse(long_entry)
        self.assertTrue(short_entry)
        self.assertEqual(
            source_entry_signals(
                close=110.0,
                sma_values=(109.0, 108.0, 107.0),
                di_plus=30.0,
                di_minus=10.0,
                adx=21.0,
                adx_threshold=21.0,
                cloud_rising=True,
                cloud_falling=False,
            ),
            (False, False),
        )

    def test_alternating_condition_uses_source_one_bar_delay(self) -> None:
        state = AlternatingConditionState()
        self.assertEqual(state.update(False, True), (False, False))
        self.assertEqual(state.update(False, False), (False, False))
        self.assertEqual(state.update(True, False), (False, False))
        self.assertEqual(state.update(False, False), (True, False))
        self.assertEqual(state.update(False, True), (True, False))
        self.assertEqual(state.update(False, False), (False, True))

    def test_masanakamura_adx_uses_source_recursive_seed(self) -> None:
        indicator = MasanakamuraAdx(3)
        for index in range(3):
            close = 100.0 + index
            indicator.update(close + 1.0, close - 1.0, close)
        self.assertTrue(indicator.initialized)
        self.assertIsNotNone(indicator.plus)
        self.assertGreater(indicator.plus or 0.0, indicator.minus or 0.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_btc_killer import strategy as _module
from strategies.sma_btc_killer.strategy import SmaBtcKillerStrategy as _Strategy
from strategies.sma_btc_killer.strategy import SmaBtcKillerConfig as _Config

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
    assert event["strategy_slug"] == "sma-btc-killer"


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
    {'order_fraction': 0.01},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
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

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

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
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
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


from strategies.sma_btc_killer.strategy import SourceSnapshot as _Snap


def _snap(side=0, close_all=False):
    return _Snap(long_entry=side == 1, short_entry=side == -1, close_all=close_all)


def _s(side=0, close_all=False, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_current_side"), **kw)
    stub.model = _NS(update=lambda *a: stub.next)
    stub.next = _snap(side, close_all)
    return stub, calls, live


def _run(stub, bar=None):
    _Strategy._process_bar(stub, bar or _mbar(), allow_orders=True)


def test_flat_signal_enters():
    stub, calls, _ = _s(side=-1)
    _run(stub)
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(side=1, long=True)
    _run(stub)
    assert calls == []


def test_warmup_bars_never_trade():
    stub, calls, _ = _s(side=1)
    _Strategy._process_bar(stub, _mbar(), allow_orders=False)
    assert calls == []


def test_trend_flip_close_is_reduce_only_and_blocks_entry():
    stub, calls, _ = _s(side=-1, close_all=True, long=True)
    _run(stub)
    assert calls == [("close", True)] and stub._deferred_entry is None
    flat, flat_calls, _ = _s(side=1, close_all=True)
    _run(flat)
    assert flat_calls == []


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True, avg=100.0)
    _run(stub, _mbar(high=100.5, low=95.01))
    assert calls == []
    _run(stub, _mbar(high=100.5, low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.next = _snap(1)
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss_at_boundary():
    stub, calls, _ = _s(short=True, avg=100.0)
    _run(stub, _mbar(high=104.99, low=99.5))
    assert calls == []
    _run(stub, _mbar(high=105.0, low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _run(stub, _mbar(high=200.5, low=190.01, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=200.5, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(side=1, short=True)
    _run(stub)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(side=1, pending=True)
    _run(stub)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
