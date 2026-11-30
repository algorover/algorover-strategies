from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.regime_switching.strategy import NEUTRAL
from strategies.regime_switching.strategy import RANGE
from strategies.regime_switching.strategy import TREND_DOWN
from strategies.regime_switching.strategy import TREND_UP
from strategies.regime_switching.strategy import RegimeSwitching
from strategies.regime_switching.strategy import RegimeSwitchingConfig
from strategies.regime_switching.strategy import classify_regime
from strategies.regime_switching.strategy import entry_signal
from strategies.regime_switching.strategy import range_bands
from strategies.regime_switching.strategy import should_exit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> RegimeSwitchingConfig:
    """构造单元测试所需的最小策略配置。"""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return RegimeSwitchingConfig(**values)


class RegimeSwitchingTests(unittest.TestCase):
    def test_classify_regime_has_transition_buffer(self) -> None:
        common = {
            "reference_price": 100.0,
            "trend_threshold_bps": 60.0,
            "range_threshold_bps": 30.0,
        }
        self.assertEqual(classify_regime(fast_ema=101.0, slow_ema=100.0, **common), TREND_UP)
        self.assertEqual(classify_regime(fast_ema=99.0, slow_ema=100.0, **common), TREND_DOWN)
        self.assertEqual(classify_regime(fast_ema=100.2, slow_ema=100.0, **common), RANGE)
        self.assertEqual(classify_regime(fast_ema=100.4, slow_ema=100.0, **common), NEUTRAL)

    def test_range_bands_use_only_supplied_history(self) -> None:
        bands = range_bands((98.0, 99.0, 100.0, 101.0, 102.0), 2.0)
        self.assertIsNotNone(bands)
        assert bands is not None
        mean, lower, upper = bands
        self.assertEqual(mean, 100.0)
        self.assertLess(lower, mean)
        self.assertGreater(upper, mean)
        self.assertIsNone(range_bands((100.0, 100.0), 2.0))

    def test_entry_signal_switches_sub_strategy_by_regime(self) -> None:
        common = {
            "breakout_high": 105.0,
            "breakout_low": 95.0,
            "range_lower": 97.0,
            "range_upper": 103.0,
            "enable_trend": True,
            "enable_range": True,
            "allow_long": True,
            "allow_short": True,
        }
        self.assertEqual(entry_signal(regime=TREND_UP, close=106.0, **common), ("LONG", "TREND"))
        self.assertEqual(entry_signal(regime=TREND_DOWN, close=94.0, **common), ("SHORT", "TREND"))
        self.assertEqual(entry_signal(regime=RANGE, close=96.0, **common), ("LONG", "RANGE"))
        self.assertEqual(entry_signal(regime=RANGE, close=104.0, **common), ("SHORT", "RANGE"))

    def test_exit_rules_cover_risk_and_regime_switch(self) -> None:
        common = {
            "entry": 100.0,
            "fast_ema": 99.0,
            "range_mean": 100.0,
            "stop_loss_pct": 3.0,
            "take_profit_pct": 6.0,
            "hold_bars": 1,
            "max_hold_bars": 72,
        }
        self.assertTrue(
            should_exit(close=106.0, is_long=True, position_mode="TREND", regime=TREND_UP, **common),
        )
        self.assertTrue(
            should_exit(close=99.0, is_long=True, position_mode="TREND", regime=RANGE, **common),
        )
        self.assertTrue(
            should_exit(close=100.5, is_long=True, position_mode="RANGE", regime=RANGE, **common),
        )
        self.assertFalse(
            should_exit(close=101.0, is_long=True, position_mode="TREND", regime=TREND_UP, **common),
        )

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            RegimeSwitching(make_config(fast_ema_period=100, slow_ema_period=100))
        with self.assertRaisesRegex(ValueError, "range_threshold_bps"):
            RegimeSwitching(make_config(range_threshold_bps=60.0, trend_threshold_bps=60.0))
        with self.assertRaisesRegex(ValueError, "enable_trend"):
            RegimeSwitching(make_config(enable_trend=False, enable_range=False))
        with self.assertRaisesRegex(ValueError, "allow_long"):
            RegimeSwitching(make_config(allow_long=False, allow_short=False))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            RegimeSwitching(make_config(warmup_days=1))

    def test_default_preset_matches_strategy_contract(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        self.assertLess(strategy["fast_ema_period"], strategy["slow_ema_period"])
        self.assertLess(strategy["range_threshold_bps"], strategy["trend_threshold_bps"])
        self.assertTrue(strategy["enable_trend"])
        self.assertTrue(strategy["enable_range"])
        self.assertEqual(strategy["instrument_id"], "SOLUSDT-PERP.BINANCE")
        self.assertTrue(strategy["allow_long"])
        self.assertFalse(strategy["allow_short"])
        self.assertFalse(preset["backtest"]["download"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.regime_switching import strategy as _module
from strategies.regime_switching.strategy import RegimeSwitching as _Strategy
from strategies.regime_switching.strategy import RegimeSwitchingConfig as _Config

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
        result = _Strategy._position_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "regime-switching"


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


# --- exits, restart and latch -------------------------------------------------------

from collections import deque as _deque
from types import MethodType as _MethodType

_INSTR = "SOLUSDT-PERP.BINANCE"


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, mode="TREND"):
    calls = []
    live = {"long": long, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTR})
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        fast_ema=_NS(value=100.0), slow_ema=_NS(value=100.0),
        _highs=_deque([101.0, 102.0]), _lows=_deque([98.0, 99.0]), _closes=_deque([99.0, 101.0]),
        _indicators_ready=lambda: True, _update_indicators=lambda bar: None,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, mode: calls.append(("enter", side)),
        _exit_pending=False, _position_mode=mode, _hold_bars=0, _cooldown_remaining=0,
        _entry_reference=0.0,
    )
    for name in ("_latch_exit", "_average_entry_price", "_reset_flat_state"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, mode=None)
    _Strategy.on_bar(stub, _mbar(98.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._cooldown_remaining == stub.config.cooldown_bars
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar(100.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(100.0))
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, mode=None)
    _Strategy.on_bar(stub, _mbar(196.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(196.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar(100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _Strategy.on_bar(stub, _mbar(50.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
