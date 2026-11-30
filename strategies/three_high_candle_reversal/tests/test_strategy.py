from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.three_high_candle_reversal as package
from strategies.three_high_candle_reversal.strategy import Candle
from strategies.three_high_candle_reversal.strategy import ThreeHighCandleReversal
from strategies.three_high_candle_reversal.strategy import ThreeHighCandleReversalConfig
from strategies.three_high_candle_reversal.strategy import should_exit_long
from strategies.three_high_candle_reversal.strategy import three_high_candle_signal


class ThreeHighCandleReversalTests(unittest.TestCase):
    def test_explicit_config_preserves_representable_fmz_defaults(self):
        config = ThreeHighCandleReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.pattern_min_percent, 0.2)
        self.assertEqual(config.pattern_max_percent, 0.5)
        self.assertEqual(config.declared_target_percent, 0.5)
        self.assertEqual(config.profit_target_percent, 1.0)
        self.assertEqual(config.stop_loss_percent, 0.4)
        self.assertEqual(config.profit_reversal_threshold, 0.47)
        self.assertEqual(config.warmup_days, 1)

    def test_signal_uses_exactly_three_prior_bullish_bars(self):
        candles = (
            Candle(100.0, 100.3, 99.9, 100.2),
            Candle(100.1, 100.5, 100.0, 100.3),
            Candle(100.2, 100.6, 100.1, 100.4),
        )

        signal = three_high_candle_signal(candles, 0.2, 0.5)

        self.assertTrue(signal.enter_long)
        self.assertAlmostEqual(signal.current_percent, 100.0 - 100.0 / 100.4 * 100.0)

    def test_signal_preserves_strict_thresholds_and_direction(self):
        at_minimum = (
            Candle(100.0, 100.2, 99.9, 100.2004008016032),
            Candle(100.1, 100.3, 100.0, 100.2),
            Candle(100.1, 100.3, 100.0, 100.2),
        )
        bearish_member = (
            Candle(100.0, 100.4, 99.9, 100.3),
            Candle(100.3, 100.4, 100.0, 100.1),
            Candle(100.1, 100.5, 100.0, 100.4),
        )

        self.assertFalse(three_high_candle_signal(at_minimum, 0.2, 0.5).enter_long)
        self.assertFalse(three_high_candle_signal(bearish_member, 0.2, 0.5).enter_long)

    def test_exit_preserves_close_based_stop_and_target(self):
        previous = Candle(100.0, 101.0, 99.0, 100.5)

        self.assertTrue(
            should_exit_long(
                entry_price=100.0,
                current_close=99.6,
                previous_candle=previous,
                position_quantity=1.0,
                profit_target_percent=1.0,
                stop_loss_percent=0.4,
                profit_reversal_threshold=0.47,
            )
        )
        self.assertTrue(
            should_exit_long(
                entry_price=100.0,
                current_close=101.0,
                previous_candle=previous,
                position_quantity=1.0,
                profit_target_percent=1.0,
                stop_loss_percent=0.4,
                profit_reversal_threshold=0.47,
            )
        )

    def test_profitable_prior_red_bar_exit_uses_quote_profit_threshold(self):
        red = Candle(100.8, 101.0, 100.2, 100.5)
        green = Candle(100.2, 101.0, 100.0, 100.8)
        arguments = {
            "entry_price": 100.0,
            "current_close": 100.5,
            "position_quantity": 1.0,
            "profit_target_percent": 1.0,
            "stop_loss_percent": 0.4,
            "profit_reversal_threshold": 0.47,
        }

        self.assertTrue(should_exit_long(previous_candle=red, **arguments))
        self.assertFalse(should_exit_long(previous_candle=green, **arguments))

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = ThreeHighCandleReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = preset["backtest"]["markets"][0]

        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertLess(config.pattern_min_percent, config.pattern_max_percent)
        self.assertFalse(preset["backtest"]["download"])
        self.assertGreaterEqual(config.warmup_days * 24, 3)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [ThreeHighCandleReversalConfig])
        self.assertEqual(strategies, [ThreeHighCandleReversal])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_high_candle_reversal import strategy as _module
from strategies.three_high_candle_reversal.strategy import ThreeHighCandleReversal as _Strategy
from strategies.three_high_candle_reversal.strategy import ThreeHighCandleReversalConfig as _Config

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
    assert event["strategy_slug"] == "three-high-candle-reversal"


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
    {"stop_loss_percent": 0.001},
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
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed 1 ETH x ETHUSDT 1d median 1860.175 (2026-05-22..2026-08-20) = 1860.175 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(50000 * 1 * 0.0372035)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entry, exit, restart and latch behaviour ---------------------------------------

from collections import deque as _deque

_INSTR = "X-PERP.BINANCE"
_C = _module.Candle
_PCT = _v3_preset()["strategy"]["stop_loss_percent"]
_BULL3 = [_C(100.0, 100.3, 99.9, 100.2), _C(100.1, 100.5, 100.0, 100.3), _C(100.2, 100.6, 100.1, 100.4)]


def _mbar(close=100.0, open_=None):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 0.1), low=f(close - 0.1), close=f(close),
               open=f(close if open_ is None else open_))


def _pos(long=True, avg=100.0):
    return _NS(is_long=long, is_short=not long, avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))


def _stub(*, position=None, record=True, pending=False, candles=()):
    calls = []
    live = {"positions": [position] if position else [], "record": record, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", previous_candles=_deque(candles, maxlen=3),
        config=_NS(instrument_id=_INSTR, bar_type="BT", pattern_min_percent=0.2, pattern_max_percent=0.75,
                   profit_target_percent=1.0, stop_loss_percent=_PCT, profit_reversal_threshold=0.47),
        cache=_NS(positions_open=lambda **kw: live["positions"] if ("strategy_id" not in kw or live["record"])
                  else []),
        _exit_pending=False,
        _has_pending_orders=lambda: live["pending"], _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_long_entry=lambda price: calls.append(("open", price)),
    )
    for name in ("_latch_exit", "_is_flat", "_append_candle"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_pattern_opens_long_through_sizing_path():
    stub, calls, _ = _stub(candles=_BULL3)
    _Strategy.on_bar(stub, _mbar(close=100.5))
    assert calls == [("open", 100.5)]


def test_close_based_stop_from_actual_fill_latches_reduce_only_close():
    green = [_C(99.0, 100.0, 98.0, 99.5), _C(99.5, 100.0, 99.0, 99.8)]
    stub, calls, live = _stub(position=_pos(avg=100.0), candles=green)
    _Strategy.on_bar(stub, _mbar(close=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(close=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live["positions"] = []
    live["pending"] = True
    stub.previous_candles.extend(_BULL3)
    _Strategy.on_bar(stub, _mbar(close=100.5))
    assert stub._exit_pending and not [c for c in calls if c[0] == "open"]
    live["pending"] = False
    stub.previous_candles.clear()
    _Strategy.on_bar(stub, _mbar(close=100.5))
    assert not stub._exit_pending and not [c for c in calls if c[0] == "open"]


def test_restart_rebuilds_stop_from_avg_px_open():
    green = [_C(199.0, 200.0, 198.0, 199.5), _C(199.5, 200.0, 199.0, 199.8)]
    stub, calls, _ = _stub(position=_pos(avg=200.0), candles=green)
    _Strategy.on_bar(stub, _mbar(close=200.0 * (100 - _PCT) / 100 + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(close=200.0 * (100 - _PCT) / 100))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(position=_pos(), record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_in_position_pattern_does_not_add():
    stub, calls, _ = _stub(position=_pos(avg=100.0), candles=_BULL3)
    _Strategy.on_bar(stub, _mbar(close=100.3, open_=100.2))
    assert not [c for c in calls if c[0] == "open"]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(position=_pos())
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
