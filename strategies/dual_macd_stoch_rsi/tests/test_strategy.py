from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_macd_stoch_rsi as strategy_package
from strategies.dual_macd_stoch_rsi.strategy import DualMacdStochRsiStrategyConfig
from strategies.dual_macd_stoch_rsi.strategy import entry_direction
from strategies.dual_macd_stoch_rsi.strategy import short_stop_price


class SignalRulesTest(unittest.TestCase):
    def test_long_signal_preserves_positive_histograms_and_source_stoch_clause(self) -> None:
        self.assertEqual(
            entry_direction(
                fast_delta=1.0,
                slow_delta=0.5,
                close=102.0,
                high=103.0,
                previous_close=100.0,
                high_two_bars_ago=100.0,
                low=101.0,
                low_two_bars_ago=99.0,
                stoch_k=40.0,
                stoch_d=30.0,
                buy_trigger=90.0,
                sell_trigger=20.0,
            ),
            "long",
        )

    def test_short_signal_preserves_negative_histograms_and_source_stoch_clause(self) -> None:
        self.assertEqual(
            entry_direction(
                fast_delta=-1.0,
                slow_delta=-0.5,
                close=98.0,
                high=99.0,
                previous_close=100.0,
                high_two_bars_ago=101.0,
                low=97.0,
                low_two_bars_ago=100.0,
                stoch_k=40.0,
                stoch_d=50.0,
                buy_trigger=90.0,
                sell_trigger=20.0,
            ),
            "short",
        )

    def test_numeric_k_boolean_rejects_zero(self) -> None:
        direction = entry_direction(
            fast_delta=1.0,
            slow_delta=0.5,
            close=102.0,
            high=103.0,
            previous_close=100.0,
            high_two_bars_ago=100.0,
            low=101.0,
            low_two_bars_ago=99.0,
            stoch_k=0.0,
            stoch_d=-1.0,
            buy_trigger=90.0,
            sell_trigger=20.0,
        )
        self.assertIsNone(direction)

    def test_short_stop_uses_source_loss_ticks(self) -> None:
        self.assertAlmostEqual(short_stop_price(100.0, 0.1, 9000), 1000.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMacdStochRsiStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_length=10,
            slow_length=21,
            signal_length=9,
            second_fast_length=31,
            second_slow_length=63,
            second_signal_length=30,
            smooth_k=3,
            smooth_d=3,
            rsi_length=11,
            stoch_length=11,
            buy_trigger=90.0,
            sell_trigger=20.0,
            short_stop_loss_ticks=9000,
            stop_loss_pct=3.0,
            warmup_days=1,
            initial_capital=5000.0,
            order_fraction=0.015013,
            max_total_exposure_fraction=0.018,
        )
        self.assertEqual(config.fast_length, 10)
        self.assertEqual(config.second_slow_length, 63)
        self.assertEqual(config.buy_trigger, 90.0)
        self.assertEqual(config.sell_trigger, 20.0)
        self.assertEqual(config.short_stop_loss_ticks, 9000)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMacdStochRsiStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.second_fast_length, config.second_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.second_slow_length + config.second_signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_macd_stoch_rsi", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DualMacdStochRsiStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "DualMacdStochRsiStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualMacdStochRsiStrategy", "DualMacdStochRsiStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-macd-stoch-rsi")
        major, minor, patch = (int(part) for part in payload["version"].split("."))
        self.assertGreaterEqual((major, minor, patch), (1, 0, 1))


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_macd_stoch_rsi import strategy as strategy_module
from strategies.dual_macd_stoch_rsi.strategy import DualMacdStochRsiStrategy, DualMacdStochRsiStrategyConfig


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
        result = DualMacdStochRsiStrategy._qty(stub, 100.0)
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
    return DualMacdStochRsiStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMacdStochRsiStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.015013)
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

INSTRUMENT = "SOLUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
NONE = None
LONG = "long"
SHORT = "short"


def _bar_stub(*, long=False, short=False, pending=False, signals=NONE, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        active_short_stop=None, short_stop_pending=False, _synchronize_short_stop=lambda: None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_defer_flip', '_submit_entry'):
        setattr(stub, name, MethodType(getattr(DualMacdStochRsiStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualMacdStochRsiStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualMacdStochRsiStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT)
    DualMacdStochRsiStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualMacdStochRsiStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_long_stop_latches_and_closes_reduce_only():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(100.5, 97.01, 98.0))
    assert calls == []
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(100.5, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(positions=[], long=False)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_while_orders_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(102.99, 99.0, 101.0))
    assert calls == []
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(103.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=LONG)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.02}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMacdStochRsiStrategy(_config(**overrides))


def test_source_short_tick_stop_is_kept_and_latches():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    stub.active_short_stop = 101.0
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_same_side_short_signal_rearms_source_stop_without_entry():
    stub, calls, _ = _bar_stub(short=True, signals=SHORT)
    DualMacdStochRsiStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and stub.short_stop_pending is True


if __name__ == "__main__":
    unittest.main()
