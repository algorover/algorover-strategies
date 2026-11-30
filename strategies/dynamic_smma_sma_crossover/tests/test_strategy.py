from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_smma_sma_crossover as strategy_package
from strategies.dynamic_smma_sma_crossover.strategy import DynamicSmmaSmaCrossoverConfig
from strategies.dynamic_smma_sma_crossover.strategy import _RollingSma
from strategies.dynamic_smma_sma_crossover.strategy import fmz_signal
from strategies.dynamic_smma_sma_crossover.strategy import DynamicSmmaSmaCrossover
from strategies.dynamic_smma_sma_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DynamicSmmaSmaCrossover
CONFIG_CLS = DynamicSmmaSmaCrossoverConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-smma-sma-crossover"
# Legacy fixed order_quantity 1.0 ETH at the benchmark-window median close 1860.175 / 5000.
LEGACY_NOTIONAL = 1.0 * 1860.175 / 5000.0
STOP_PARAMS = ("stop_loss_pct",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class SignalRulesTest(unittest.TestCase):
    def test_crosses_enter_in_both_source_directions(self) -> None:
        self.assertEqual(fmz_signal(9.0, 10.0, 11.0, 10.0), "ENTER_LONG")
        self.assertEqual(fmz_signal(11.0, 10.0, 9.0, 10.0), "ENTER_SHORT")

    def test_equal_previous_values_can_start_a_cross(self) -> None:
        self.assertEqual(fmz_signal(10.0, 10.0, 10.1, 10.0), "ENTER_LONG")
        self.assertEqual(fmz_signal(10.0, 10.0, 9.9, 10.0), "ENTER_SHORT")

    def test_non_crossing_values_do_not_emit_a_signal(self) -> None:
        self.assertIsNone(fmz_signal(9.0, 10.0, 9.5, 10.0))
        self.assertIsNone(fmz_signal(11.0, 10.0, 10.5, 10.0))

    def test_rolling_sma_waits_for_the_complete_window(self) -> None:
        average = _RollingSma(3)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertFalse(average.initialized)
        average.update_raw(3.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)
        average.update_raw(6.0)
        self.assertEqual(average.value, 11.0 / 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicSmmaSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=20,
            slow_length=50,
            take_profit_ticks=150,
            warmup_days=51,
        )
        self.assertEqual(config.fast_length, 20)
        self.assertEqual(config.slow_length, 50)
        self.assertEqual(config.take_profit_ticks, 150)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicSmmaSmaCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_smma_sma_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicSmmaSmaCrossover")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicSmmaSmaCrossoverConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicSmmaSmaCrossover", "DynamicSmmaSmaCrossoverConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-smma-sma-crossover")
        self.assertTrue(payload["version"])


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




def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not (state["long"] or state["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry=None, _entry_sides={},
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True)
    Strategy._change_direction(stub, OrderSide.BUY, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry == (OrderSide.BUY, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._pending_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._pending_entry = (OrderSide.BUY, 100.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True)
    Strategy._change_direction(stub, OrderSide.BUY, 100.0)
    assert calls == []


def test_stop_loss_boundaries_use_actual_average_entry():
    stub, _, _ = _stub(long=True)
    assert not Strategy._stop_hit(stub, 101.0, 90.01, is_long=True)
    assert Strategy._stop_hit(stub, 101.0, 90.0, is_long=True)
    assert not Strategy._stop_hit(stub, 109.99, 99.0, is_long=False)
    assert Strategy._stop_hit(stub, 110.0, 99.0, is_long=False)
    stub, _, _ = _stub(long=True, open_positions=[])
    assert Strategy._stop_hit(stub, 101.0, 99.0, is_long=True)


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_loss_cancels_take_profit_closes_and_latches():
    stub, calls, state = _stub(long=True)
    stub.fast_sma = SimpleNamespace(update_raw=lambda v: None, initialized=False)
    stub.slow_sma = stub.fast_sma
    Strategy._process_bar(stub, _bar(101.0, 90.0, 91.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_entry is None
    state.update(long=False, positions=[], pending=True)
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is True
    state["pending"] = False
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is False
    stub._pending_entry = (OrderSide.SELL, 100.0)
    stub._exit_pending = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
