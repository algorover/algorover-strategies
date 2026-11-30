from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_ema_crossover_trend_strategy as strategy_package
from strategies.dual_ema_crossover_trend_strategy.strategy import DualEmaCrossoverTrendStrategyConfig
from strategies.dual_ema_crossover_trend_strategy.strategy import entry_signal
from strategies.dual_ema_crossover_trend_strategy.strategy import exit_triggered


class SignalRulesTest(unittest.TestCase):
    def test_fast_average_crossover_sets_direction(self) -> None:
        self.assertEqual(entry_signal(100, 100, 9, 10, 11, 10, True), "LONG")
        self.assertEqual(entry_signal(100, 100, 11, 10, 9, 10, True), "SHORT")

    def test_price_crossover_requires_matching_average_trend(self) -> None:
        self.assertEqual(entry_signal(9, 11, 10, 8, 10, 8, True), "LONG")
        self.assertEqual(entry_signal(11, 9, 10, 12, 10, 12, True), "SHORT")
        self.assertIsNone(entry_signal(9, 11, 10, 12, 10, 12, True))

    def test_session_only_gates_entries(self) -> None:
        self.assertIsNone(entry_signal(100, 100, 9, 10, 11, 10, False))

    def test_long_and_short_take_profit(self) -> None:
        self.assertTrue(exit_triggered("LONG", 106, 100, 100, 106, 5, 2, False))
        self.assertTrue(exit_triggered("SHORT", 100, 94, 100, 94, 5, 2, False))

    def test_trailing_stop_uses_position_apex(self) -> None:
        self.assertTrue(exit_triggered("LONG", 110, 107, 100, 110, 20, 3, True))
        self.assertTrue(exit_triggered("SHORT", 93, 90, 100, 90, 20, 3, True))
        self.assertFalse(exit_triggered("LONG", 110, 107, 100, 110, 20, 3, False))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualEmaCrossoverTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_length=10,
            slow_length=20,
            take_profit_pips=55.0,
            stop_loss_pips=11.0,
            use_trading_session=True,
            trading_session="0400-1500",
            use_trailing_stop=True,
            warmup_days=2,
        )
        self.assertEqual((config.fast_length, config.slow_length), (10, 20))
        self.assertEqual((config.take_profit_pips, config.stop_loss_pips), (55.0, 11.0))
        self.assertTrue(config.use_trading_session)
        self.assertTrue(config.use_trailing_stop)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualEmaCrossoverTrendStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 12, config.slow_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_ema_crossover_trend_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DualEmaCrossoverTrendStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "DualEmaCrossoverTrendStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualEmaCrossoverTrendStrategy", "DualEmaCrossoverTrendStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-ema-crossover-trend-strategy")



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dual_ema_crossover_trend_strategy import strategy as _module
from strategies.dual_ema_crossover_trend_strategy.strategy import DualEmaCrossoverTrendStrategy as _Strategy
from strategies.dual_ema_crossover_trend_strategy.strategy import DualEmaCrossoverTrendStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-ema-crossover-trend-strategy"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"fast_length": 30}, {"trading_session": "25:00-1500"}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(75.065, rel=1e-3)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0 and profile["shorting_required"] is True


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _flip_stub(**kw):
    stub, calls, state = _order_stub(**kw)
    for name in ("_route", "_guard"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True)
    stub._route(_Side.BUY, 101.0, is_long=False, is_short=True)
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 101.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 101.0) and stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flip_stub(long=True)
    stub._route(_Side.SELL, 99.0, is_long=True, is_short=False)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(long=True)
    stub2._route(_Side.SELL, 99.0, is_long=True, is_short=False)
    state2["positions"], state2["pending"] = [], True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_same_side_or_pending_does_not_trade():
    stub, calls, _ = _flip_stub(long=True)
    stub._route(_Side.BUY, 100.0, is_long=True, is_short=False)
    stub2, calls2, _ = _flip_stub(pending=True)
    stub2._route(_Side.BUY, 100.0, is_long=False, is_short=False)
    assert calls == [] and calls2 == []


def test_v3_stop_guard_cancels_closes_and_drops_deferred_reversal():
    stub, calls, _ = _flip_stub(long=True, avg_px_open=100.0)
    stub._deferred_entry = (_Side.SELL, 95.0)
    blocked, _, _ = stub._guard(_market_bar(101.0, 90.0, 95.0))
    assert blocked and stub._exit_pending is True and stub._deferred_entry is None
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    short, short_calls, _ = _flip_stub(short=True, avg_px_open=100.0)
    assert short._guard(_market_bar(109.99, 99.0, 105.0)) == (False, False, True)
    assert short._guard(_market_bar(110.0, 99.0, 105.0))[0] is True
    assert short_calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, open_positions=[])
    assert stub._guard(_market_bar(101.0, 99.0, 100.0))[0] is True
    assert ("close", _INSTRUMENT, True) in calls


def _ts_stub(should_exit=False, **kw):
    stub, calls, state = _flip_stub(**kw)
    ema = _NS(update_raw=lambda v: None, initialized=True, value=100.0)
    stub.fast, stub.slow = ema, ema
    stub.previous_price = stub.previous_fast = stub.previous_slow = 100.0
    stub.tracked_position = "LONG" if kw.get("long") else "SHORT" if kw.get("short") else "FLAT"
    stub.entry_price, stub.apex = 100.0, 100.0
    stub._position = _MethodType(_Strategy._position, stub)
    stub._update_lifecycle = lambda *a: None
    stub._should_exit = lambda *a: should_exit
    stub._session_open = lambda ts: True
    return stub, calls, state


def test_v3_process_bar_flat_signal_enters_through_sizing(monkeypatch):
    monkeypatch.setattr(_module, "entry_signal", lambda *a: "LONG")
    stub, calls, _ = _ts_stub()
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.5, open_=100.0), trade=True)
    assert calls == [("enter", _Side.BUY, 100.5)]


def test_v3_process_bar_reversal_closes_first_and_defers(monkeypatch):
    monkeypatch.setattr(_module, "entry_signal", lambda *a: "SHORT")
    stub, calls, _ = _ts_stub(long=True)
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.5, open_=100.0), trade=True)
    assert calls == [("close", _INSTRUMENT, True)] and stub._deferred_entry == (_Side.SELL, 100.5)


def test_v3_process_bar_source_trailing_exit_latches(monkeypatch):
    monkeypatch.setattr(_module, "entry_signal", lambda *a: "SHORT")
    stub, calls, _ = _ts_stub(should_exit=True, long=True)
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.5, open_=100.0), trade=True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_process_bar_pct_backstop_applies_with_trailing_disabled(monkeypatch):
    monkeypatch.setattr(_module, "entry_signal", lambda *a: None)
    stub, calls, _ = _ts_stub(long=True, avg_px_open=100.0)
    stub.config.use_trailing_stop = False
    _Strategy._process_bar(stub, _market_bar(101.0, 90.0, 91.0, open_=100.0), trade=True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
