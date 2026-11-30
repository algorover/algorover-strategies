from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.tue_adx_macd_confluence_v10.strategy import SourceAdx
from strategies.tue_adx_macd_confluence_v10.strategy import SourceMacd
from strategies.tue_adx_macd_confluence_v10.strategy import TueAdxMacdConfluenceV10Config
from strategies.tue_adx_macd_confluence_v10.strategy import confluence_direction
from strategies.tue_adx_macd_confluence_v10.strategy import next_trade_state


class SourceSignalTest(unittest.TestCase):
    def test_confluence_preserves_strict_source_direction(self) -> None:
        self.assertEqual(
            confluence_direction(
                di_plus=25.0,
                di_minus=10.0,
                macd_line=2.0,
                signal_line=1.0,
            ),
            1,
        )
        self.assertEqual(
            confluence_direction(
                di_plus=10.0,
                di_minus=25.0,
                macd_line=1.0,
                signal_line=2.0,
            ),
            -1,
        )
        self.assertEqual(
            confluence_direction(
                di_plus=25.0,
                di_minus=10.0,
                macd_line=1.0,
                signal_line=2.0,
            ),
            0,
        )
        self.assertEqual(
            confluence_direction(
                di_plus=10.0,
                di_minus=10.0,
                macd_line=2.0,
                signal_line=1.0,
            ),
            0,
        )

    def test_trade_state_holds_until_confluence_changes_side(self) -> None:
        self.assertEqual(next_trade_state(0, 1), 1)
        self.assertEqual(next_trade_state(1, 0), 1)
        self.assertEqual(next_trade_state(1, -1), -1)
        self.assertEqual(next_trade_state(-1, 0), -1)


class SourceIndicatorTest(unittest.TestCase):
    def test_adx_uses_source_di_and_smoothing_defaults(self) -> None:
        adx = SourceAdx(di_length=14, smoothing=10)
        for index in range(23):
            price = 100.0 + index
            adx.update(price + 1.0, price - 1.0, price)
            self.assertFalse(adx.initialized)
            if index == 14:
                self.assertIsNotNone(adx.plus)
                self.assertIsNotNone(adx.minus)
        adx.update(124.0, 122.0, 123.0)
        self.assertTrue(adx.initialized)
        self.assertAlmostEqual(adx.plus or 0.0, 50.0)
        self.assertAlmostEqual(adx.minus or 0.0, 0.0)
        self.assertAlmostEqual(adx.value or 0.0, 100.0)

    def test_macd_uses_first_value_ema_seed(self) -> None:
        macd = SourceMacd(fast_period=12, slow_period=26, signal_period=9)
        macd.update(100.0)
        self.assertEqual(macd.line, 0.0)
        self.assertEqual(macd.signal, 0.0)
        macd.update(101.0)
        self.assertGreater(macd.line or 0.0, macd.signal or 0.0)


class PackageContractTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = TueAdxMacdConfluenceV10Config(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.adx_length, 14)
        self.assertEqual(config.adx_smoothing, 10)
        self.assertEqual(config.macd_fast_length, 12)
        self.assertEqual(config.macd_slow_length, 26)
        self.assertEqual(config.macd_signal_length, 9)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TueAdxMacdConfluenceV10Config(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreaterEqual(config.warmup_days * 6, config.adx_length + config.adx_smoothing)

    def test_strategy_is_discoverable(self) -> None:
        resolved = resolve_strategy("tue_adx_macd_confluence_v10", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.config_cls, TueAdxMacdConfluenceV10Config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.tue_adx_macd_confluence_v10 import strategy as _module
from strategies.tue_adx_macd_confluence_v10.strategy import TueAdxMacdConfluenceV10Strategy as _Strategy
from strategies.tue_adx_macd_confluence_v10.strategy import TueAdxMacdConfluenceV10Config as _Config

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
    assert event["strategy_slug"] == "tue-adx-macd-confluence-v10"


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639393)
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
    cfg.update(instrument_id=_INSTR, bar_type="BT", trade_start_ns=1)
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


def _vstub(**kw):
    stub, calls, live = _stub(**kw)
    stub._risk_exit_active = _MethodType(_Strategy._risk_exit_active, stub)
    stub._current_side = _MethodType(_Strategy._current_side, stub)
    stub._submit_market_target = _MethodType(_Strategy._submit_market_target, stub)
    stub._processed = []
    stub._process_bar = lambda bar, allow_orders: stub._processed.append(allow_orders)
    return stub, calls, live


def test_flat_target_enters():
    stub, calls, live = _vstub()
    stub._submit_market_target(1, 100.0)
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_defers_entry():
    stub, calls, live = _vstub(long=True)
    stub._submit_market_target(-1, 100.0)
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.SELL, 100.0)
    stub, calls, live = _vstub(short=True)
    stub._submit_market_target(1, 100.0)
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)


def test_pending_order_blocks_entry():
    stub, calls, live = _vstub(pending=True)
    stub._submit_market_target(1, 100.0)
    assert not _entries(calls)


def test_stop_latches_reduce_only_and_blocks_orders():
    stub, calls, live = _vstub(long=True)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._processed == [False]
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and stub._processed == [False, False]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and stub._processed == [False, False, True]


def test_short_stop_latches():
    stub, calls, live = _vstub(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._processed == [False]


def test_restart_without_record_closes():
    stub, calls, live = _vstub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
