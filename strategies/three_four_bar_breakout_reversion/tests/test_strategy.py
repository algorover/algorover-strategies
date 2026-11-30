from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.three_four_bar_breakout_reversion as package
from strategies.three_four_bar_breakout_reversion.strategy import Candle
from strategies.three_four_bar_breakout_reversion.strategy import detect_setups
from strategies.three_four_bar_breakout_reversion.strategy import is_gap_bar
from strategies.three_four_bar_breakout_reversion.strategy import stop_price_for_signal
from strategies.three_four_bar_breakout_reversion.strategy import take_profit_price
from strategies.three_four_bar_breakout_reversion.strategy import ThreeFourBarBreakoutReversion
from strategies.three_four_bar_breakout_reversion.strategy import ThreeFourBarBreakoutReversionConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class ThreeFourBarBreakoutReversionTests(unittest.TestCase):
    def test_config_uses_representable_fmz_defaults(self):
        config = ThreeFourBarBreakoutReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.gap_bar_multiplier, 1.5)
        self.assertEqual(config.gap_body_ratio, 0.65)
        self.assertEqual(config.top_tolerance, 0.1)
        self.assertEqual(config.profit_multiplier, 2.0)
        self.assertEqual(config.atr_period, 1000)

    def test_gap_bar_uses_strict_range_and_inclusive_body_thresholds(self):
        self.assertTrue(is_gap_bar(Candle(100.0, 116.0, 100.0, 111.0), 10.0, 1.5, 0.65))
        self.assertFalse(is_gap_bar(Candle(100.0, 115.0, 100.0, 115.0), 10.0, 1.5, 0.65))
        self.assertFalse(is_gap_bar(Candle(100.0, 116.0, 100.0, 110.0), 10.0, 1.5, 0.65))

    def test_three_bar_bull_setup_and_stop_match_source(self):
        candles = [
            Candle(90.0, 110.0, 90.0, 108.0),
            Candle(105.0, 109.0, 102.0, 107.0),
            Candle(107.0, 112.0, 106.0, 111.0),
        ]
        signals = detect_setups(candles, [True, False, False], 0.1)

        self.assertTrue(signals.three_bar_bull)
        self.assertTrue(signals.enter_long)
        self.assertEqual(stop_price_for_signal(signals, candles), 102.0)

    def test_three_bar_bear_is_detected_but_source_entry_guard_suppresses_it(self):
        candles = [
            Candle(110.0, 110.0, 90.0, 92.0),
            Candle(95.0, 98.0, 91.0, 93.0),
            Candle(93.0, 89.0, 84.0, 86.0),
        ]
        signals = detect_setups(candles, [True, False, False], 0.1)

        self.assertTrue(signals.three_bar_bear)
        self.assertFalse(signals.enter_short)

    def test_four_bar_bear_setup_preserves_high_based_trigger_and_exit_prices(self):
        candles = [
            Candle(110.0, 110.0, 90.0, 92.0),
            Candle(95.0, 98.0, 91.0, 93.0),
            Candle(94.0, 97.0, 92.0, 93.0),
            Candle(92.0, 89.0, 84.0, 86.0),
        ]
        signals = detect_setups(candles, [True, False, False, False], 0.1)

        self.assertTrue(signals.four_bar_bear)
        self.assertTrue(signals.enter_short)
        stop = stop_price_for_signal(signals, candles)
        self.assertEqual(stop, 98.0)
        self.assertEqual(take_profit_price(88.0, stop, False, 2.0), 68.0)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        config = ThreeFourBarBreakoutReversionConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            gap_bar_multiplier=strategy["gap_bar_multiplier"],
            gap_body_ratio=strategy["gap_body_ratio"],
            top_tolerance=strategy["top_tolerance"],
            profit_multiplier=strategy["profit_multiplier"],
            atr_period=strategy["atr_period"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [ThreeFourBarBreakoutReversionConfig])
        self.assertEqual(strategies, [ThreeFourBarBreakoutReversion])

    def test_python_sources_are_english_only(self):
        for path in PACKAGE_ROOT.rglob("*.py"):
            self.assertIsNone(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", path.read_text()), path)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_four_bar_breakout_reversion import strategy as _module
from strategies.three_four_bar_breakout_reversion.strategy import ThreeFourBarBreakoutReversion as _Strategy
from strategies.three_four_bar_breakout_reversion.strategy import ThreeFourBarBreakoutReversionConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-four-bar-breakout-reversion"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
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
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed trade_size 1 HYPE x HYPEUSDT 1d median 61.133 (2026-05-22..2026-08-20) ~= 61.133 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(30000 * 1 * 0.00203777)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- protection, reversal, restart and latch behaviour ------------------------------

_INSTR = "X-PERP.BINANCE"
_Signals = _module.SetupSignals
_C = _module.Candle
_NONE = _Signals()
_BULL = _Signals(three_bar_bull=True)
_BEAR = _Signals(four_bar_bear=True)
_CANDLES = [_C(100, 104, 96, 103), _C(100, 103, 97, 101), _C(101, 102, 98, 100), _C(100, 101, 99, 100)]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _pos(long=True):
    return _NS(is_long=long, is_short=not long, avg_px_open=100.0, quantity=_NS(as_double=lambda: 2.0))


def _stub(*, position=None, pending=False, opening=False, signal=_NONE, stop=None, protected=False):
    calls = []
    live = {"positions": [position] if position else [], "pending": pending, "opening": opening,
            "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", _candles=list(_CANDLES),
        config=_NS(instrument_id=_INSTR, bar_type="BT"),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _update_setup=lambda bar: live["signal"],
        _pending_stop=stop, _protection_submitted=protected,
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: live["pending"], _has_pending=lambda: live["pending"],
        _has_opening_order=lambda: live["opening"],
        _submit_protection=lambda **kw: calls.append(("protect", kw["is_long"], kw["entry_price"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=lambda side, price, stop: calls.append(("open", side, price, stop)),
    )
    for name in ("_latch_exit", "_is_flat", "_stop_breached"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_setup_opens_with_setup_stop():
    stub, calls, _ = _stub(signal=_BULL)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("open", _Side.BUY, 100.0, 98.0)]


def test_protection_submitted_after_fill_from_actual_entry():
    stub, calls, _ = _stub(position=_pos(True), stop=95.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("protect", True, 100.0)]


def test_restart_position_without_stop_state_is_closed_and_latched():
    stub, calls, live = _stub(position=_pos(True), stop=None, signal=_BULL)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live["positions"] = []
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "open"]
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "open"]


def test_completed_bar_through_stop_closes_reduce_only():
    stub, calls, _ = _stub(position=_pos(True), stop=99.0, protected=True)
    _Strategy.on_bar(stub, _mbar(low=99.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=99.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(position=_pos(False), stop=101.0, protected=True)
    _Strategy.on_bar(stub, _mbar(high=101.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(position=_pos(True), stop=95.0, protected=True, signal=_BEAR)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry[0] == _Side.SELL and stub._deferred_entry[2] == 103.0
    entry = stub._deferred_entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still in position -> no entry
    assert not [c for c in calls if c[0] == "open"]
    live["positions"] = []
    live["opening"] = True
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not [c for c in calls if c[0] == "open"]
    live["opening"] = False
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert [c for c in calls if c[0] == "open"] == [("open", _Side.SELL, 100.0, 103.0)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(position=_pos(True))
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
