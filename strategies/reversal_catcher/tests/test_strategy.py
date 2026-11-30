from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.reversal_catcher.strategy import PriceBar
from strategies.reversal_catcher.strategy import ReversalCatcher
from strategies.reversal_catcher.strategy import ReversalCatcherConfig
from strategies.reversal_catcher.strategy import evaluate_entry
from strategies.reversal_catcher.strategy import exit_triggered


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def source_default_config(**overrides) -> ReversalCatcherConfig:
    """Construct the representable FMZ defaults without using the mutable preset."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "bb_length": 20,
        "bb_multiplier": 1.5,
        "fast_ema_length": 21,
        "slow_ema_length": 50,
        "rsi_length": 14,
        "overbought": 70.0,
        "oversold": 30.0,
        "trade_type": "Both",
        "end_of_day": 1500,
        "market_always_on": False,
        "warmup_days": 3,
    }
    values.update(overrides)
    return ReversalCatcherConfig(**values)


class ReversalCatcherTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        config = source_default_config()
        strategy = ReversalCatcher(config)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(float(config.bb_multiplier), 1.5)
        self.assertEqual(config.fast_ema_length, 21)
        self.assertEqual(config.slow_ema_length, 50)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(float(config.overbought), 70.0)
        self.assertEqual(float(config.oversold), 30.0)
        self.assertEqual(config.end_of_day, 1500)
        self.assertFalse(config.market_always_on)
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = ReversalCatcherConfig(**strategy_values)
        strategy = ReversalCatcher(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertGreaterEqual(payload["backtest"]["days"], 1)

    def test_long_entry_preserves_reversal_direction_and_levels(self) -> None:
        previous = PriceBar(open=91.0, high=92.0, low=89.0, close=90.0)
        current = PriceBar(open=91.0, high=96.0, low=90.0, close=95.0)
        signal = evaluate_entry(
            previous=previous,
            current=current,
            previous_upper=110.0,
            previous_lower=93.0,
            current_basis=97.0,
            current_upper=105.0,
            current_lower=91.0,
            previous_rsi=29.0,
            current_rsi=31.0,
            fast_ema=98.0,
            slow_ema=100.0,
            overbought=70.0,
            oversold=30.0,
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "LONG")
        self.assertEqual(signal.stop, previous.low)
        self.assertEqual(signal.target, 97.0)

    def test_short_entry_preserves_reversal_direction_and_levels(self) -> None:
        previous = PriceBar(open=109.0, high=111.0, low=108.0, close=110.0)
        current = PriceBar(open=109.0, high=110.0, low=101.0, close=104.0)
        signal = evaluate_entry(
            previous=previous,
            current=current,
            previous_upper=107.0,
            previous_lower=90.0,
            current_basis=102.0,
            current_upper=109.0,
            current_lower=95.0,
            previous_rsi=72.0,
            current_rsi=68.0,
            fast_ema=102.0,
            slow_ema=100.0,
            overbought=70.0,
            oversold=30.0,
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "SHORT")
        self.assertEqual(signal.stop, previous.high)
        self.assertEqual(signal.target, 95.0)

    def test_entry_requires_rsi_cross_and_opposing_trend(self) -> None:
        previous = PriceBar(open=91.0, high=92.0, low=89.0, close=90.0)
        current = PriceBar(open=91.0, high=96.0, low=90.0, close=95.0)
        base = {
            "previous": previous,
            "current": current,
            "previous_upper": 110.0,
            "previous_lower": 93.0,
            "current_basis": 97.0,
            "current_upper": 105.0,
            "current_lower": 91.0,
            "previous_rsi": 31.0,
            "current_rsi": 32.0,
            "fast_ema": 98.0,
            "slow_ema": 100.0,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertIsNone(evaluate_entry(**base))
        base["previous_rsi"] = 29.0
        base["fast_ema"] = 101.0
        self.assertIsNone(evaluate_entry(**base))

    def test_close_based_stop_and_target_are_directional(self) -> None:
        self.assertTrue(exit_triggered(direction="LONG", close=89.0, stop=90.0, target=110.0))
        self.assertTrue(exit_triggered(direction="LONG", close=111.0, stop=90.0, target=110.0))
        self.assertFalse(exit_triggered(direction="LONG", close=100.0, stop=90.0, target=110.0))
        self.assertTrue(exit_triggered(direction="SHORT", close=111.0, stop=110.0, target=90.0))
        self.assertTrue(exit_triggered(direction="SHORT", close=89.0, stop=110.0, target=90.0))
        self.assertFalse(exit_triggered(direction="SHORT", close=100.0, stop=110.0, target=90.0))

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ReversalCatcher(source_default_config(bb_multiplier=4.1))
        with self.assertRaises(ValueError):
            ReversalCatcher(source_default_config(oversold=75.0))
        with self.assertRaises(ValueError):
            ReversalCatcher(source_default_config(end_of_day=1560))
        with self.assertRaises(ValueError):
            ReversalCatcher(source_default_config(warmup_days=2))


import json  # noqa: E402,F811
from pathlib import Path  # noqa: E402,F811

from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.reversal_catcher import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.ReversalCatcher
CONFIG_CLS = strategy_module.ReversalCatcherConfig
SIZE_METHOD = "_qty"
SLUG = "reversal-catcher"
LEGACY_NOTIONAL = 0.639246
INVALID = [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = []


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Exit latch / reversal behaviour (stubbed engine) -------------------------------

from strategies.reversal_catcher.strategy import EntrySignal  # noqa: E402

STUB_INSTRUMENT = "TEST-PERP.BINANCE"
BOUND = ["_latch_exit", "_is_flat", "_submit_entry", "on_position_closed", "_levels_recorded",
         "_clear_exit_levels"]


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _catcher_stub(*, long=False, short=False, pending=False, levels=(90.0, 110.0), signal=None,
                  cutoff=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(instrument_id=STUB_INSTRUMENT, market_always_on=False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bars=[PriceBar(100.0, 100.0, 100.0, 100.0)],
        _stop_price=levels[0] if levels else None, _target_price=levels[1] if levels else None,
        _exit_pending=False, _deferred_entry=None,
        _append_bar=lambda bar: None,
        _after_daily_cutoff=lambda bar: cutoff,
        _is_long=lambda: state["long"], _is_short=lambda: state["short"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(close):
    return SimpleNamespace(bar_type="BAR", close=_px(close))


def _run(stub, close, signal=None):
    with patch.object(strategy_module, "calculate_entry", return_value=signal):
        Strategy.on_bar(stub, _bar(close))


def test_entry_bar_stop_latches_reduce_only_without_entry():
    stub, calls, _ = _catcher_stub(long=True)
    _run(stub, 90.5)
    assert calls == []
    _run(stub, 90.0)
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price is None


def test_restart_position_without_levels_is_closed_via_latch():
    stub, calls, _ = _catcher_stub(short=True, levels=None)
    _run(stub, 100.0, EntrySignal("SHORT", 105.0, 95.0))
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _catcher_stub(pending=True, levels=None)
    stub._exit_pending = True
    _run(stub, 100.0, EntrySignal("LONG", 95.0, 105.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 100.0)
    assert stub._exit_pending is False


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _catcher_stub(short=True)
    _run(stub, 100.0, EntrySignal("LONG", 95.0, 105.0))
    assert calls == [("close", STUB_INSTRUMENT, True)] and stub._deferred_entry == OrderSide.BUY
    stub.on_position_closed(SimpleNamespace(instrument_id=STUB_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, state = _catcher_stub(short=True)
    _run(stub, 100.0, EntrySignal("LONG", 95.0, 105.0))
    state["positions"], state["short"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=STUB_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert (stub._stop_price, stub._target_price) == (95.0, 105.0)


def test_flat_signal_enters_directly_and_cutoff_flattens():
    stub, calls, _ = _catcher_stub(levels=None)
    _run(stub, 100.0, EntrySignal("SHORT", 105.0, 95.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _catcher_stub(long=True, cutoff=True)
    _run(stub, 100.0)
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
