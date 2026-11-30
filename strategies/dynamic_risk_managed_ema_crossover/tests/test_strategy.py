import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from strategies.dynamic_risk_managed_ema_crossover import (
    DynamicRiskManagedEmaCrossover,
    DynamicRiskManagedEmaCrossoverConfig,
)
from strategies.dynamic_risk_managed_ema_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strategy = DynamicRiskManagedEmaCrossover
CONFIG_CLS = DynamicRiskManagedEmaCrossoverConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-risk-managed-ema-crossover"
# Source size equity * risk / (close * risk) == full balance notional.
LEGACY_NOTIONAL = 1.0
STOP_PARAMS = ("risk_percent",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"risk_percent": 0.05},
    {"risk_percent": 100.0},
]


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicRiskManagedEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            risk_percent=1.0,
            reward_multiplier=2.0,
            trail_offset_percent=0.5,
            warmup_days=21,
        )
        strategy = DynamicRiskManagedEmaCrossover(config)

        self.assertEqual(strategy.config.fast_length, 9)
        self.assertEqual(strategy.config.slow_length, 21)
        self.assertEqual(strategy.config.risk_percent, 1.0)
        self.assertEqual(strategy.config.reward_multiplier, 2.0)
        self.assertEqual(strategy.config.trail_offset_percent, 0.5)

    def test_crosses_enter_long_then_exit_long(self) -> None:
        strategy = self._strategy()

        initial = strategy._evaluate_cross(10.0, 11.0)
        entry = strategy._evaluate_cross(12.0, 11.5)
        steady = strategy._evaluate_cross(13.0, 12.0)
        exit_ = strategy._evaluate_cross(11.0, 12.0)

        self.assertFalse(initial.enter_long)
        self.assertTrue(entry.enter_long)
        self.assertFalse(steady.enter_long)
        self.assertTrue(exit_.exit_long)

    def test_risk_levels_and_trailing_exit_match_source_defaults(self) -> None:
        strategy = self._strategy()
        state = strategy._new_risk_state(100.0)
        strategy._long_risk = state

        self.assertAlmostEqual(state.stop_price, 99.0)
        self.assertAlmostEqual(state.take_profit_price, 102.0)
        self.assertAlmostEqual(state.trail_offset, 0.5)
        self.assertFalse(strategy._advance_risk_state(high=101.0, low=99.6))
        self.assertTrue(strategy._advance_risk_state(high=101.2, low=100.4))

    def test_fixed_stop_has_priority_when_bar_spans_both_bracket_prices(self) -> None:
        strategy = self._strategy()
        strategy._long_risk = strategy._new_risk_state(100.0)

        self.assertTrue(strategy._advance_risk_state(high=103.0, low=98.0))
        self.assertIsNone(strategy._long_risk)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        instrument = InstrumentId.from_str(values["instrument_id"])
        bar_type = BarType.from_str(values["bar_type"])
        config = DynamicRiskManagedEmaCrossoverConfig(
            instrument_id=instrument,
            bar_type=bar_type,
            fast_length=values["fast_length"],
            slow_length=values["slow_length"],
            risk_percent=values["risk_percent"],
            reward_multiplier=values["reward_multiplier"],
            trail_offset_percent=values["trail_offset_percent"],
            warmup_days=values["warmup_days"],
        )

        self.assertIsInstance(DynamicRiskManagedEmaCrossover(config), DynamicRiskManagedEmaCrossover)
        self.assertTrue(values["bar_type"].startswith(f"{values['instrument_id']}-"))
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], values["instrument_id"])
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], values["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_risk_managed_ema_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, DynamicRiskManagedEmaCrossoverConfig)
        self.assertIs(descriptor.strategy_cls, DynamicRiskManagedEmaCrossover)

    @staticmethod
    def _strategy() -> DynamicRiskManagedEmaCrossover:
        config = DynamicRiskManagedEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        return DynamicRiskManagedEmaCrossover(config)


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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




BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=None, protective=False, risk=True):
    calls = []
    state = {"pending": pending, "long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, risk_percent=1.0, reward_multiplier=2.0,
                               trail_offset_percent=0.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        _exit_pending=False, _long_risk=object() if (long and risk) else None,
        _advance_risk_state=lambda high, low: protective,
        _update_indicators=lambda bar: signal,
        _has_open_long=lambda: state["long"],
        _has_pending=lambda: state["pending"],
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_exit_long", "_new_risk_state"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


SIGNAL = strategy_module._CrossSignal


def test_entry_goes_through_managed_sizing_once():
    stub, calls, _ = _bar_stub(signal=SIGNAL(enter_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY)]
    assert stub._long_risk.stop_price == pytest.approx(99.0)


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=SIGNAL(enter_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signal=SIGNAL(enter_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == []


def test_protective_exit_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, protective=True, signal=SIGNAL(enter_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 98.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_long_without_risk_levels_is_closed():
    stub, calls, _ = _bar_stub(long=True, risk=False, signal=SIGNAL())
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_crossover_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signal=SIGNAL(exit_long=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=SIGNAL(enter_long=True))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)
