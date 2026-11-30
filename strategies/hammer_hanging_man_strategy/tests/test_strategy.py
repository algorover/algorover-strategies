import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hammer_hanging_man_strategy import (
    HammerHangingManStrategy,
    HammerHangingManStrategyConfig,
)
from strategies.hammer_hanging_man_strategy import strategy as strategy_module
from strategies.hammer_hanging_man_strategy.strategy import detect_candle_pattern


class HammerHangingManStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = HammerHangingManStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            body_length_multiplier=5,
            lower_shadow_ratio=1.0,
            hold_periods=26,
        )
        strategy = HammerHangingManStrategy(config)
        self.assertEqual(strategy.config.body_length_multiplier, 5)
        self.assertEqual(strategy.config.lower_shadow_ratio, 1.0)
        self.assertEqual(strategy.config.hold_periods, 26)

    def test_detects_bullish_hammer(self):
        signal = detect_candle_pattern(
            100.0,
            101.0,
            90.0,
            101.0,
            body_length_multiplier=5,
            lower_shadow_ratio=1.0,
        )
        self.assertEqual(signal, 1)

    def test_detects_bearish_hanging_man(self):
        signal = detect_candle_pattern(
            101.0,
            102.0,
            90.0,
            100.0,
            body_length_multiplier=5,
            lower_shadow_ratio=1.0,
        )
        self.assertEqual(signal, -1)

    def test_rejects_large_body(self):
        signal = detect_candle_pattern(
            100.0,
            110.0,
            99.0,
            109.0,
            body_length_multiplier=5,
            lower_shadow_ratio=1.0,
        )
        self.assertEqual(signal, 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = HammerHangingManStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, 1.0)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "hammer_hanging_man_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, HammerHangingManStrategy)
        self.assertIs(descriptor.config_cls, HammerHangingManStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = HammerHangingManStrategy
SLUG = "hammer-hanging-man-strategy"
LEGACY_NOTIONAL = 0.1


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
        result = Strategy._quantity(stub, 100.0)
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
    return HammerHangingManStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
])
def test_invalid_config_rejected(overrides):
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is True


# --- Reversal / loss-exit / hold behaviour (stubbed engine) ---------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
STOP_PCT = 5.0


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=0,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              hold_periods=26):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=STOP_PCT,
                               body_length_multiplier=3, lower_shadow_ratio=1.0,
                               hold_periods=hold_periods),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bar_index=-1, _entry_bar_index=None, _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_stage"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _on_bar(stub, bar, signal=0):
    with patch.object(strategy_module, "detect_candle_pattern", return_value=signal):
        Strategy.on_bar(stub, bar)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.5), signal=1)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None and stub._entry_bar_index == stub._bar_index


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.5), signal=-1)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.5), signal=-1)
    state2["positions"], state2["long"], state2["pending"] = [], False, True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_uses_actual_average_entry_and_latches_without_entry():
    level = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _market_bar(101.0, level + 0.01, level + 0.5), signal=-1)
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _market_bar(101.0, level, level + 0.5), signal=-1)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    level = 100.0 * (100.0 + STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(short=True)
    _on_bar(stub, _market_bar(level - 0.01, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    _on_bar(stub, _market_bar(level, 99.0, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    # After a restart the stop is rebuilt from the cached avg_px_open every bar; a net
    # position without a strategy position record cannot be protected and is closed.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_restarted_position_with_record_uses_rebuilt_stop():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [] and stub._entry_bar_index == stub._bar_index
    _on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0), signal=1)
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0), signal=1)
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0), signal=1)
    assert not _entries(calls) and not [c for c in calls if c[0] == "close"]


def test_hold_period_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, hold_periods=2)
    for _ in range(2):
        _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == []
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._entry_bar_index is None


def test_pending_order_blocks_entry():
    stub, calls, _ = _bar_stub(pending=True)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0), signal=1)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
