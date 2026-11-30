import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_b_intelligent_tracking_strategy import (
    DualBIntelligentTrackingStrategy,
    DualBIntelligentTrackingStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualBIntelligentTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            need_long=True,
            need_short=True,
            bb_length=20,
            bb_mult=2.0,
            bollinger_source="ohlc4",
            use_trend_entry=True,
            use_counter_trend_entry=True,
            from_year=2018,
            from_month=1,
            from_day=1,
            to_year=2100,
            to_month=12,
            to_day=31,
            show_bands=True,
        )
        strategy = DualBIntelligentTrackingStrategy(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bb_mult, 2.0)
        self.assertEqual(strategy.config.bollinger_source, "ohlc4")

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualBIntelligentTrackingStrategyConfig(**values)
        strategy = DualBIntelligentTrackingStrategy(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, 30)
        self.assertIsInstance(strategy, DualBIntelligentTrackingStrategy)

    def test_trend_and_counter_trend_signal_directions(self):
        long_trend, short_trend = DualBIntelligentTrackingStrategy._entry_signals(
            open_price=101.0,
            close_price=100.0,
            basis=99.0,
            upper=102.0,
            lower=96.0,
            position_average_price=0.0,
            is_flat=True,
            use_trend_entry=True,
            use_counter_trend_entry=False,
        )
        self.assertTrue(long_trend)
        self.assertFalse(short_trend)
        long_counter, short_counter = DualBIntelligentTrackingStrategy._entry_signals(
            open_price=100.0,
            close_price=105.0,
            basis=100.0,
            upper=104.0,
            lower=96.0,
            position_average_price=0.0,
            is_flat=True,
            use_trend_entry=False,
            use_counter_trend_entry=True,
        )
        self.assertFalse(long_counter)
        self.assertTrue(short_counter)

    def test_exit_precedence_matches_pine_expression(self):
        exit_long = DualBIntelligentTrackingStrategy._should_exit(
            is_long=True,
            is_short=False,
            open_price=100.0,
            close_price=100.1,
            body=0.1,
            body_ema=10.0,
        )
        exit_small_short = DualBIntelligentTrackingStrategy._should_exit(
            is_long=False,
            is_short=True,
            open_price=100.0,
            close_price=99.9,
            body=0.1,
            body_ema=10.0,
        )
        exit_large_short = DualBIntelligentTrackingStrategy._should_exit(
            is_long=False,
            is_short=True,
            open_price=100.0,
            close_price=94.0,
            body=6.0,
            body_ema=10.0,
        )
        self.assertTrue(exit_long)
        self.assertFalse(exit_small_short)
        self.assertTrue(exit_large_short)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_b_intelligent_tracking_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualBIntelligentTrackingStrategyConfig)
        self.assertIs(descriptor.strategy_cls, DualBIntelligentTrackingStrategy)


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_b_intelligent_tracking_strategy import strategy as strategy_module
from strategies.dual_b_intelligent_tracking_strategy.strategy import DualBIntelligentTrackingStrategy, DualBIntelligentTrackingStrategyConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualBIntelligentTrackingStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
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
    return DualBIntelligentTrackingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualBIntelligentTrackingStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
_SIGNAL = {"open": 100.0, "close": 100.5, "body": 0.5, "body_ema": 1.0, "basis": 100.0,
           "upper": 102.0, "lower": 98.0}


def _bar_stub(*, long=False, short=False, pending=False, entries=(False, False), exit_=False,
              avg_px_open=100.0, open_positions=None, in_window=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, need_long=True,
                               need_short=True, use_trend_entry=True, use_counter_trend_entry=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: dict(_SIGNAL),
        _in_date_window=lambda bar: in_window,
        _should_exit=lambda **kw: exit_,
        _entry_signals=lambda **kw: entries,
        _position_average_price=lambda: avg_px_open,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip"):
        setattr(stub, name, MethodType(getattr(DualBIntelligentTrackingStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, entries=(True, False))
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualBIntelligentTrackingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, entries=(False, True))
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    DualBIntelligentTrackingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, entries=(False, True))
    DualBIntelligentTrackingStrategy.on_bar(stub2, _market_bar(101.0, 99.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualBIntelligentTrackingStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_loss_latches_even_outside_date_window():
    stub, calls, _ = _bar_stub(long=True, in_window=False, avg_px_open=100.0)
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(100.5, 95.01))
    assert calls == []
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(100.5, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, entries=(True, False))
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(105.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, entries=(True, False))
    stub._exit_pending = True
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_source_exit_is_reduce_only_and_same_side_does_not_add():
    stub, calls, _ = _bar_stub(long=True, exit_=True)
    DualBIntelligentTrackingStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, entries=(True, False))
    DualBIntelligentTrackingStrategy.on_bar(stub2, _market_bar(101.0, 99.0))
    assert calls2 == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualBIntelligentTrackingStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
