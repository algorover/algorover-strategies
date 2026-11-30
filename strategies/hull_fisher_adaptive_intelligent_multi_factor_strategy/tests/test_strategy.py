from __future__ import annotations

import ast
import json
import unittest
from math import log
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy import HullFisherAdaptiveConfig
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy import HullFisherAdaptiveStrategy
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy import strategy as strategy_module
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy.strategy import CommodityChannelIndex
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy.strategy import SignalDecision
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy.strategy import HullFisherTransform
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy.strategy import HullMovingAverage
from strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy.strategy import evaluate_signals


class IndicatorTest(unittest.TestCase):
    def test_hma_matches_source_weighting(self) -> None:
        indicator = HullMovingAverage(4)
        outputs = [indicator.update(value) for value in [1.0, 2.0, 3.0, 4.0, 5.0]]
        self.assertEqual(outputs[:4], [None, None, None, None])
        self.assertAlmostEqual(outputs[4], 5.0)

    def test_cci_uses_configured_source_series(self) -> None:
        indicator = CommodityChannelIndex(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertAlmostEqual(indicator.update(3.0), 100.0)

    def test_fisher_matches_recursive_source_formula(self) -> None:
        indicator = HullFisherTransform(9)
        first = indicator.update(10.0)
        expected_first = 0.5 * log((1.0 - 0.33) / (1.0 + 0.33))
        self.assertAlmostEqual(first, expected_first)
        second = indicator.update(11.0)
        raw = 0.66 * 0.5 + 0.67 * -0.33
        expected_second = 0.5 * log((1.0 + raw) / (1.0 - raw)) + 0.5 * expected_first
        self.assertAlmostEqual(second, expected_second)
        self.assertAlmostEqual(indicator.previous_value, first)


class SignalTest(unittest.TestCase):
    def test_fmz_defaults_open_long_and_close_short(self) -> None:
        decision = evaluate_signals(
            fisher=0.5,
            previous_fisher=0.4,
            hma=102.0,
            previous_hma=101.0,
            cci=20.0,
            previous_cci=10.0,
            upper_line=5.0,
            lower_line=-5.0,
            entry_outside_lines=True,
            entry_past_zero=True,
            use_hma=True,
            use_cci=True,
            close_on_fisher=True,
            close_on_hma=True,
        )
        self.assertEqual(decision.entry_side, 1)
        self.assertFalse(decision.close_long)
        self.assertTrue(decision.close_short)

    def test_hma_only_source_branch_still_requires_cci_direction(self) -> None:
        common = dict(
            fisher=0.5,
            previous_fisher=0.4,
            hma=102.0,
            previous_hma=101.0,
            upper_line=5.0,
            lower_line=-5.0,
            entry_outside_lines=True,
            entry_past_zero=True,
            use_hma=True,
            use_cci=False,
            close_on_fisher=True,
            close_on_hma=True,
        )
        blocked = evaluate_signals(cci=10.0, previous_cci=20.0, **common)
        allowed = evaluate_signals(cci=20.0, previous_cci=10.0, **common)
        self.assertEqual(blocked.entry_side, 0)
        self.assertEqual(allowed.entry_side, 1)

    def test_outside_line_short_preserves_source_direction(self) -> None:
        decision = evaluate_signals(
            fisher=6.0,
            previous_fisher=6.5,
            hma=99.0,
            previous_hma=100.0,
            cci=-20.0,
            previous_cci=-10.0,
            upper_line=5.0,
            lower_line=-5.0,
            entry_outside_lines=True,
            entry_past_zero=False,
            use_hma=True,
            use_cci=True,
            close_on_fisher=True,
            close_on_hma=True,
        )
        self.assertEqual(decision.entry_side, -1)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = HullFisherAdaptiveConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            period=14,
            signal_length=9,
            upper_line=5.0,
            lower_line=-5.0,
            price_source="open",
            entry_outside_lines=True,
            entry_past_zero=True,
            use_hma=True,
            use_cci=True,
            close_on_fisher=True,
            close_on_hma=True,
        )
        self.assertEqual(config.period, 14)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.price_source, "open")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy.pop("instrument_id"))
        bar_type = BarType.from_str(strategy.pop("bar_type"))
        config = HullFisherAdaptiveConfig(instrument_id=instrument_id, bar_type=bar_type, **strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.hull_fisher_adaptive_intelligent_multi_factor_strategy as package

        self.assertEqual(package.__all__, ["HullFisherAdaptiveConfig", "HullFisherAdaptiveStrategy"])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "hull_fisher_adaptive_intelligent_multi_factor_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, HullFisherAdaptiveConfig)
        self.assertIs(descriptor.strategy_cls, HullFisherAdaptiveStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy = HullFisherAdaptiveStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.001, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 1000) / 1000),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.0639 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hull-fisher-adaptive-intelligent-multi-factor-strategy"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _decision(entry=0, close_long=False, close_short=False):
    return SignalDecision(entry_side=entry, close_long=close_long, close_short=close_short)


def _bar_stub(*, long=False, short=False, decision=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": False}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _process_bar=lambda bar: decision,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_apply_decision"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, ts=10):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, ts_event=ts, high=value(high), low=value(low),
                           close=value(close))


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(decision=_decision(entry=1))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, decision=_decision(entry=1, close_short=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, decision=_decision(entry=1))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, decision=_decision(entry=1))
    Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_signal_close_is_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, decision=_decision(close_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_stop_loss_boundary_long_and_short_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(short, _market_bar(109.99, 99.0, 105.0))
    assert short_calls == []
    Strategy.on_bar(short, _market_bar(110.0, 99.0, 105.0))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_does_not_reverse_even_with_opposite_signal():
    stub, calls, _ = _bar_stub(long=True, decision=_decision(entry=-1), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 89.0, 89.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_cached_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(220.0, 199.0, 210.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(decision=_decision(entry=1))
    state["pending"] = True
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HullFisherAdaptiveConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source fixed 1 BTC at the 2026-05-22..2026-08-20 median close 63924.6.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(63924.6, rel=0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
