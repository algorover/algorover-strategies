from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import BarValues
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import IndicatorValues
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import MovingAverageState
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import SupertrendState
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import TrendHunterMfStrategyConfig
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import entry_signal


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def source_default_config(**overrides: object) -> TrendHunterMfStrategyConfig:
    """Construct the explicit FMZ defaults without coupling them to the preset."""
    values: dict[str, object] = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        "ema_length": 200,
        "atr_period": 10,
        "supertrend_multiplier": 3.0,
        "conversion_period": 9,
        "base_period": 26,
        "lagging_period": 52,
        "displacement": 26,
        "wave_channel_length": 9,
        "wave_average_length": 12,
        "overbought_level": 60.0,
        "oversold_level": -60.0,
        "money_flow_length": 60,
        "money_flow_multiplier": 190.0,
        "money_flow_ma_type": "SMA",
        "enter_longs": True,
        "enter_shorts": True,
        "price_outside_cloud": True,
        "price_action_mode": "Close",
        "price_above_below_ema": False,
        "price_ema_mode": "Close",
        "supertrend_transitions": True,
        "ema_outside_cloud": True,
        "ema_above_below_cloud": False,
        "money_flow_enabled": False,
        "wavetrend_enabled": False,
        "wavetrend_overbought_oversold": False,
        "supertrend_exits": True,
    }
    values.update(overrides)
    return TrendHunterMfStrategyConfig(**values)


class TrendHunterMfRulesTest(unittest.TestCase):
    def test_explicit_source_defaults_are_representable(self) -> None:
        config = source_default_config()
        self.assertEqual(config.ema_length, 200)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.supertrend_multiplier, 3.0)
        self.assertEqual((config.conversion_period, config.base_period, config.lagging_period), (9, 26, 52))
        self.assertEqual(config.displacement, 26)
        self.assertTrue(config.price_outside_cloud)
        self.assertTrue(config.supertrend_transitions)
        self.assertTrue(config.ema_outside_cloud)
        self.assertFalse(config.money_flow_enabled)
        self.assertFalse(config.wavetrend_enabled)

    def test_default_conditions_preserve_long_and_short_direction(self) -> None:
        config = source_default_config()
        long_values = IndicatorValues(90.0, 110.0, 100.0, (95.0, 125.0, 1), None, None, None)
        short_values = IndicatorValues(120.0, 110.0, 100.0, (85.0, 115.0, -1), None, None, None)
        self.assertEqual(entry_signal(config, BarValues(111.0, 113.0, 109.0, 112.0), long_values), "LONG")
        self.assertEqual(entry_signal(config, BarValues(99.0, 101.0, 97.0, 98.0), short_values), "SHORT")

    def test_ema_outside_cloud_is_direction_neutral_like_source(self) -> None:
        config = source_default_config()
        values = IndicatorValues(90.0, 110.0, 100.0, (85.0, 115.0, -1), None, None, None)
        self.assertEqual(entry_signal(config, BarValues(99.0, 101.0, 97.0, 98.0), values), "SHORT")

    def test_price_mode_honors_full_candle_boundaries(self) -> None:
        config = source_default_config(price_action_mode="Full Candle")
        indicators = IndicatorValues(90.0, 110.0, 100.0, (95.0, 125.0, 1), None, None, None)
        self.assertEqual(entry_signal(config, BarValues(112.0, 114.0, 111.0, 113.0), indicators), "LONG")
        self.assertIsNone(entry_signal(config, BarValues(112.0, 114.0, 109.0, 113.0), indicators))

    def test_moving_average_uses_sma_seed(self) -> None:
        state = MovingAverageState(3, "EMA")
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(2.0))
        self.assertEqual(state.update(3.0), 2.0)
        self.assertEqual(state.update(4.0), 3.0)

    def test_supertrend_waits_for_atr_period(self) -> None:
        state = SupertrendState(3, 3.0)
        self.assertIsNone(state.update(11.0, 9.0, 10.0))
        self.assertIsNone(state.update(12.0, 10.0, 11.0))
        self.assertEqual(state.update(13.0, 11.0, 12.0), (6.0, 18.0, 1))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = TrendHunterMfStrategyConfig(**strategy)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_length + 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trendhunter_mf_multi_timeframe_trend_strategy import strategy as _module
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import TrendHunterMfStrategy as _Strategy
from strategies.trendhunter_mf_multi_timeframe_trend_strategy.strategy import TrendHunterMfStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "trendhunter-mf-multi-timeframe-trend-strategy"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.1}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    assert c.order_fraction == pytest.approx(0.01 * 64319.05 / (c.initial_capital * c.leverage))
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


def _s(signal=None, *, st=(90.0, 110.0, 1), **kw):
    stub, calls, live = _stub(**kw)
    stub.signal = signal
    stub.indicators = _NS(update=lambda values: _NS(supertrend=st))
    _patcher = _patch.object(_module, "entry_signal", lambda cfg, values, ind: stub.signal)
    _patcher.start()
    return stub, calls, live, _patcher


def _run(stub, bar):
    _Strategy._process_bar(stub, bar, allow_orders=True)


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters_both_sides():
    stub, calls, _, p = _s("LONG")
    try:
        _run(stub, _sbar())
        stub.signal = "SHORT"
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_same_side_signal_does_not_add_and_pending_blocks():
    stub, calls, _, p = _s("LONG", long=True)
    stub2, calls2, _, p2 = _s("LONG", pending=True)
    try:
        _run(stub, _sbar())
        _run(stub2, _sbar())
    finally:
        p.stop()
        p2.stop()
    assert not _entries(calls) and not _entries(calls2)


def test_supertrend_exit_closes_reduce_only():
    stub, calls, _, p = _s(None, long=True, st=(100.5, 110.0, 1))
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("close", True)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live, p = _s(None, long=True)
    try:
        _run(stub, _mbar(high=100.1, low=95.01, close=100.0))
        assert calls == []
        stub.signal = "LONG"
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
    stub, calls, _, p = _s(None, short=True, st=(90.0, 120.0, -1))
    try:
        _run(stub, _mbar(high=104.99, low=99.9, close=100.0))
        assert calls == []
        _run(stub, _mbar(high=105.0, low=99.9, close=100.0))
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _, p = _s(None, long=True, avg=200.0, st=(90.0, 300.0, 1))
    try:
        _run(stub, _mbar(high=200.1, low=190.01, close=200.0))
        assert calls == []
        _run(stub, _mbar(high=200.1, low=190.0, close=200.0))
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _, p = _s(None, long=True, record=False)
    try:
        _run(stub, _sbar())
    finally:
        p.stop()
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live, p = _s("LONG", short=True)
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


def test_preset_order_meets_btc_minimum_notional():
    c = _v3_config()
    assert c.initial_capital * c.leverage * c.order_fraction >= 100.0

if __name__ == "__main__":
    unittest.main()
