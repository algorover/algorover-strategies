"""Pure contracts for the Trend Trigger Factor regime strategy."""

from __future__ import annotations

import math
import json
from pathlib import Path
import unittest

from strategies.trend_trigger_factor_regime.strategy import (
    TrendTriggerFactor,
    TrendTriggerFactorRegime,
    TrendTriggerFactorRegimeConfig,
    ttf_cross_actions,
    validate_parameters,
)


class TrendTriggerFactorRegimeTests(unittest.TestCase):
    def test_ttf_uses_two_completed_windows_without_lookahead(self) -> None:
        state = TrendTriggerFactor(4)
        bars = [
            (10.0, 8.0),
            (11.0, 9.0),
            (12.0, 10.0),
            (13.0, 11.0),
            (12.0, 10.0),
            (13.0, 11.0),
            (14.0, 12.0),
            (15.0, 13.0),
        ]
        values = [state.update(*bar) for bar in bars]
        self.assertEqual(values[:7], [None] * 7)
        self.assertAlmostEqual(values[7], 80.0)

    def test_ttf_flat_market_is_finite_and_zero(self) -> None:
        state = TrendTriggerFactor(4)
        values = [state.update(100.0, 100.0) for _ in range(8)]
        self.assertEqual(values[-1], 0.0)
        self.assertTrue(math.isfinite(values[-1]))

    def test_ttf_rejects_short_period_and_invalid_bars(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 4"):
            TrendTriggerFactor(3)
        with self.assertRaisesRegex(ValueError, "finite"):
            TrendTriggerFactor(4).update(math.nan, 9.0)
        with self.assertRaisesRegex(ValueError, "high"):
            TrendTriggerFactor(4).update(8.0, 9.0)

    def test_parameters_require_ordered_thresholds_and_bounded_exposure(self) -> None:
        validate_parameters(15, 200, 100.0, 50.0, 0.5)
        invalid = [
            (3, 200, 100.0, 50.0, 0.5),
            (15, 3, 100.0, 50.0, 0.5),
            (15, 200, 0.0, 0.0, 0.5),
            (15, 200, 100.0, -1.0, 0.5),
            (15, 200, 100.0, 100.0, 0.5),
            (15, 200, 100.0, 50.0, 0.0),
            (15, 200, 100.0, 50.0, 1.01),
        ]
        for arguments in invalid:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_parameters(*arguments)

    def test_completed_cross_enters_only_with_matching_ema_regime(self) -> None:
        self.assertEqual(
            ttf_cross_actions(90.0, 110.0, 101.0, 100.0, False, False, 100.0, 50.0),
            (False, "LONG"),
        )
        self.assertEqual(
            ttf_cross_actions(-90.0, -110.0, 99.0, 100.0, False, False, 100.0, 50.0),
            (False, "SHORT"),
        )
        self.assertEqual(
            ttf_cross_actions(90.0, 110.0, 99.0, 100.0, False, False, 100.0, 50.0),
            (False, None),
        )

    def test_exit_and_same_bar_opposite_reversal_are_explicit(self) -> None:
        self.assertEqual(
            ttf_cross_actions(60.0, 40.0, 101.0, 100.0, True, False, 100.0, 50.0),
            (True, None),
        )
        self.assertEqual(
            ttf_cross_actions(-60.0, -40.0, 99.0, 100.0, False, True, 100.0, 50.0),
            (True, None),
        )
        self.assertEqual(
            ttf_cross_actions(-90.0, -110.0, 99.0, 100.0, True, False, 100.0, 50.0),
            (True, "SHORT"),
        )
        self.assertEqual(
            ttf_cross_actions(90.0, 110.0, 101.0, 100.0, False, True, 100.0, 50.0),
            (True, "LONG"),
        )

    def test_strategy_exports_native_config_and_adapter(self) -> None:
        self.assertEqual(TrendTriggerFactorRegimeConfig.__name__, "TrendTriggerFactorRegimeConfig")
        self.assertEqual(TrendTriggerFactorRegime.__name__, "TrendTriggerFactorRegime")

    def test_default_preset_locks_native_backtest_contract(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(
                encoding="utf-8",
            )
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], "ETHUSDT-PERP.BINANCE")
        self.assertEqual(
            strategy["bar_type"],
            "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertGreaterEqual(strategy["ttf_period"], 4)
        self.assertGreaterEqual(strategy["ema_period"], 4)
        self.assertEqual(strategy["ttf_period"], 20)
        self.assertEqual(strategy["ema_period"], 300)
        self.assertEqual(strategy["entry_threshold"], 75.0)
        self.assertEqual(strategy["exit_threshold"], 0.0)
        self.assertEqual(strategy["leverage"] * strategy["order_fraction"], 0.5)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_publish_candidate_has_v2_manifest(self) -> None:
        strategy_dir = Path(__file__).parents[1]
        manifest = json.loads(
            (strategy_dir / "marketplace.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["slug"], "trend-trigger-factor-regime")
        self.assertTrue(manifest["version"])
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        for translation in manifest["translations"].values():
            self.assertEqual(set(translation), {"name", "summary", "description"})

        compatibility = json.loads(
            (strategy_dir / "exchange_compatibility.json").read_text(
                encoding="utf-8",
            )
        )
        self.assertEqual(compatibility["schema_version"], 1)
        self.assertEqual(compatibility["strategy"], "trend_trigger_factor_regime")
        self.assertEqual(compatibility["assessment_basis"], "strategy_logic_only")
        self.assertIn("BINANCE", compatibility["strategy_logic_compatible_exchanges"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trend_trigger_factor_regime import strategy as _module
from strategies.trend_trigger_factor_regime.strategy import TrendTriggerFactorRegime as _Strategy
from strategies.trend_trigger_factor_regime.strategy import TrendTriggerFactorRegimeConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "trend-trigger-factor-regime"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.7}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    c = strategy.config
    assert c.leverage * c.order_fraction == pytest.approx(0.5)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ["stop_loss_pct"]:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    ns = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    ns.instrument_id = _INSTR
    for key, value in (cfg or {}).items():
        setattr(ns, key, value)
    stub = _NS(
        id="S-1", signal_bar_type=full.bar_type, instrument=object(), config=ns,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      is_flat=lambda i: not (live["long"] or live["short"])),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _s(actions=(False, None), *, prior=10.0, **kw):
    stub, calls, live = _stub(**kw)
    stub.previous_ttf = prior
    stub._update = lambda bar: (20.0, 100.0)
    _patcher = _patch.object(_module, "ttf_cross_actions", lambda *a: stub.actions)
    _patcher.start()
    stub.actions = actions
    return stub, calls, live, _patcher


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def _run(stub, bar):
    _Strategy.on_bar(stub, bar)


def test_flat_signal_enters_and_short_enters():
    stub, calls, _, p = _s((False, "LONG"))
    try:
        _run(stub, _sbar())
        stub.actions = (False, "SHORT")
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_zero_cross_exit_closes_reduce_only():
    stub, calls, _, p = _s((True, None), long=True)
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _, p = _s((False, "LONG"), pending=True)
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert not _entries(calls)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live, p = _s(long=True)
    try:
        _run(stub, _mbar(high=100.1, low=95.01, close=100.0))
        assert calls == []
        stub.actions = (False, "LONG")
        _run(stub, _mbar(high=100.1, low=95.0, close=100.0))
        assert calls == [("cancel",), ("close", True)] and stub._exit_pending
        _flat(live)
        live["pending"] = True
        _run(stub, _sbar())
        assert stub._exit_pending and not _entries(calls)
        live["pending"] = False
        _run(stub, _sbar())
    finally:
        p.stop()
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _, p = _s(short=True)
    try:
        _run(stub, _mbar(high=104.99, low=99.9, close=100.0))
        assert calls == []
        _run(stub, _mbar(high=105.0, low=99.9, close=100.0))
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _, p = _s(long=True, avg=200.0)
    try:
        _run(stub, _mbar(high=200.1, low=190.01, close=200.0))
        assert calls == []
        _run(stub, _mbar(high=200.1, low=190.0, close=200.0))
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _, p = _s(long=True, record=False)
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live, p = _s((True, "LONG"), short=True)
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())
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

if __name__ == "__main__":
    unittest.main()
