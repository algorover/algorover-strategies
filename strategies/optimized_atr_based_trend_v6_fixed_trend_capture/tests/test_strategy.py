from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import ExitLevels
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import OptimizedAtrBasedTrendV6FixedTrendCaptureConfig
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import PineRsi
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import WilderAtr
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import build_exit_levels
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import entry_signal
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import exit_signal


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = OptimizedAtrBasedTrendV6FixedTrendCaptureConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.length_smma, 8)
        self.assertEqual(config.length_ema, 50)
        self.assertEqual(config.supertrend_factor, 2.0)
        self.assertEqual(config.supertrend_length, 5)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_smoothing, 50)
        self.assertEqual(config.atr_multiplier_tp, 5.0)
        self.assertEqual(config.atr_multiplier_tsl, 3.5)
        self.assertEqual(config.atr_stop_multiplier, 0.8)
        self.assertEqual(config.break_even_multiplier, 2.0)
        self.assertEqual(config.rsi_length, 14)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = OptimizedAtrBasedTrendV6FixedTrendCaptureConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.atr_length + config.atr_smoothing - 1)


class SourceIndicatorTest(unittest.TestCase):
    def test_atr_seeds_with_simple_average_then_uses_wilder_update(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_rsi_uses_wilder_gain_and_loss_smoothing(self) -> None:
        indicator = PineRsi(period=3)
        for close in (10.0, 11.0, 10.0, 12.0):
            indicator.update(close)
        self.assertAlmostEqual(indicator.value or 0.0, 75.0)


class SourceSignalTest(unittest.TestCase):
    def test_entry_preserves_direction_thresholds_and_atr_filter(self) -> None:
        common = {
            "ema": 100.0,
            "supertrend": 99.0,
            "atr": 2.0,
            "atr_mean": 2.0,
            "atr_history": (1.5, 1.7, 1.9),
            "tp_hit": False,
        }
        self.assertEqual(entry_signal(close=101.0, rsi=45.1, **common), 1)
        self.assertEqual(entry_signal(close=101.0, rsi=45.0, **common), 0)
        short = {**common, "ema": 100.0, "supertrend": 101.0}
        self.assertEqual(entry_signal(close=99.0, rsi=44.9, **short), -1)
        self.assertEqual(entry_signal(close=99.0, rsi=45.0, **short), 0)
        self.assertEqual(entry_signal(close=101.0, rsi=60.0, **{**common, "tp_hit": True}), 0)

    def test_entry_accepts_atr_above_one_percent_of_its_mean(self) -> None:
        self.assertEqual(
            entry_signal(
                close=101.0,
                ema=100.0,
                supertrend=99.0,
                rsi=46.0,
                atr=2.03,
                atr_mean=2.0,
                atr_history=(2.1, 2.1, 2.1),
                tp_hit=False,
            ),
            1,
        )

    def test_literal_exit_levels_preserve_source_arithmetic(self) -> None:
        long_levels = build_exit_levels(
            side=1,
            close=100.0,
            average_price=100.0,
            atr=2.0,
            take_profit_multiplier=5.0,
            trailing_multiplier=3.5,
            stop_multiplier=0.8,
            break_even_multiplier=2.0,
        )
        self.assertEqual(long_levels, ExitLevels(110.0, 94.4, 7.0, 104.0))
        self.assertTrue(exit_signal(side=1, high=101.0, low=100.0, levels=long_levels))
        short_levels = build_exit_levels(
            side=-1,
            close=100.0,
            average_price=100.0,
            atr=2.0,
            take_profit_multiplier=5.0,
            trailing_multiplier=3.5,
            stop_multiplier=0.8,
            break_even_multiplier=2.0,
        )
        self.assertEqual(short_levels, ExitLevels(90.0, 105.6, 7.0, 96.0))
        self.assertTrue(exit_signal(side=-1, high=100.0, low=99.0, levels=short_levels))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.optimized_atr_based_trend_v6_fixed_trend_capture import strategy as _module
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import OptimizedAtrBasedTrendV6FixedTrendCaptureStrategy as _Strategy
from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import OptimizedAtrBasedTrendV6FixedTrendCaptureConfig as _Config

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
    assert event["strategy_slug"] == "optimized-atr-based-trend-v6-fixed-trend-capture"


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
    {'order_fraction': 0.003},
    {'max_total_exposure_fraction': 1.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01860175)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- ATR exits, latch, reversal and restart -----------------------------------------

from collections import deque as _deque
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.optimized_atr_based_trend_v6_fixed_trend_capture.strategy import ExitLevels as _Levels

_INSTRUMENT = "X.BINANCE"


def _ind(value):
    return _NS(update=lambda *a: None, value=value, initialized=True)


def _astub(*, long=False, short=False, record=True, pending=False, signal=0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=100.0, quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    ema, st, rsi = {1: (90.0, 95.0, 60.0), -1: (110.0, 105.0, 30.0), 0: (100.0, 100.0, 50.0)}[signal]
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        atr=_ind(10.0), atr_mean=_ind(5.0), ema=_ind(ema), rsi=_ind(rsi), supertrend=_ind(st),
        _atr_history=_deque([1.0, 1.0, 1.0], maxlen=3), _previous_bullish=None, _previous_bearish=None,
        _last_side=1 if long else -1 if short else 0, _tp_hit=False, _has_closed_trade=False,
        _exit_levels=None, _pending_entry_levels=None, _pending_entry_side=0,
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_process_bar", "_current_side", "_open_positions", "_average_price",
                 "_submit_market_target", "_has_pending", "_flip", "on_position_closed",
                 "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _abar(close=100.0, high=None, low=None):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(high=f(high if high is not None else close), low=f(low if low is not None else close), close=f(close))


_SAFE_LONG = _Levels(take_profit=200.0, fixed_stop=50.0, trail_offset=1.0, break_even_stop=50.0)
_SAFE_SHORT = _Levels(take_profit=50.0, fixed_stop=200.0, trail_offset=1.0, break_even_stop=200.0)


def test_flat_signal_enters_and_arms_levels_next_bar():
    stub, calls, state = _astub(signal=1)
    stub._process_bar(_abar(), allow_orders=True)
    assert calls == [("enter", _Side.BUY)] and stub._pending_entry_side == 1
    state.update(long=True, positions=[_NS(avg_px_open=100.0, quantity=_NS(as_double=lambda: 1.0))])
    stub.ema = stub.supertrend = _ind(100.0)
    stub._process_bar(_abar(close=100.0, low=100.0, high=100.0), allow_orders=True)
    assert stub._exit_levels is not None and stub._exit_levels.fixed_stop == pytest.approx(72.0)


def test_exit_level_hit_latches_reduce_only_close_until_flat():
    stub, calls, state = _astub(long=True)
    stub._exit_levels = _Levels(take_profit=200.0, fixed_stop=90.0, trail_offset=1.0, break_even_stop=50.0)
    stub._process_bar(_abar(low=90.01), allow_orders=True)
    assert calls == []
    stub._process_bar(_abar(low=90.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.ema, stub.supertrend, stub.rsi = _ind(90.0), _ind(95.0), _ind(60.0)
    stub._process_bar(_abar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _astub(short=True, signal=1)
    stub._exit_levels = _SAFE_SHORT
    stub._process_bar(_abar(), allow_orders=True)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_reversed_side_arms_pending_levels():
    stub, calls, _ = _astub(long=True)
    stub._last_side = -1
    stub._pending_entry_levels, stub._pending_entry_side = _SAFE_LONG, 1
    stub._process_bar(_abar(), allow_orders=True)
    assert stub._exit_levels is _SAFE_LONG and calls == []


def test_restart_position_without_exit_levels_is_closed():
    stub, calls, _ = _astub(long=True)
    stub._process_bar(_abar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _astub(short=True, record=False)
    stub._exit_levels = _SAFE_SHORT
    stub._process_bar(_abar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _astub(pending=True, signal=1)
    stub._process_bar(_abar(), allow_orders=True)
    assert calls == []
