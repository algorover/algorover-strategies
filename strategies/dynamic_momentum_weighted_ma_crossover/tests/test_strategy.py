from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_momentum_weighted_ma_crossover.strategy import BollingerLevels
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import (
    DynamicMomentumWeightedMaCrossoverConfig,
)
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import EntryKind
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import MomentumAdjustedEma
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import select_entry
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import should_exit


class DynamicMomentumWeightedMaCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DynamicMomentumWeightedMaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=80,
            slow_period=144,
            bollinger_period=80,
            bollinger_multiplier=1.0,
            breakout_multiplier=3.0,
            use_ema_basis=False,
            stop_loss_pct=5.0,
            warmup_days=14,
        )

        self.assertEqual(config.fast_period, 80)
        self.assertEqual(config.slow_period, 144)
        self.assertEqual(config.bollinger_period, 80)
        self.assertEqual(config.bollinger_multiplier, 1.0)
        self.assertEqual(config.breakout_multiplier, 3.0)
        self.assertFalse(config.use_ema_basis)

    def test_maema_uses_momentum_and_positive_change_probability(self) -> None:
        indicator = MomentumAdjustedEma(4)
        for value in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
            indicator.update(value)

        self.assertEqual(indicator.momentum_period, 2)
        self.assertEqual(indicator.probability_period, 2)
        self.assertAlmostEqual(indicator.value, 9.442033988749895)

    def test_bollinger_levels_use_population_deviation(self) -> None:
        levels = BollingerLevels(period=4, use_ema=False)
        for value in [1.0, 2.0, 3.0, 4.0]:
            levels.update(value)

        inner_high, break_low = levels.levels(1.0, 3.0)
        self.assertAlmostEqual(inner_high, 3.618033988749895)
        self.assertAlmostEqual(break_low, -0.8541019662496847)

    def test_entry_precedence_and_source_filters(self) -> None:
        self.assertIs(
            select_entry(9.0, 10.0, 11.0, 10.0, 12.0, 13.0, 7.0, 8.0),
            EntryKind.CROSSOVER,
        )
        self.assertIs(
            select_entry(9.0, 10.0, 11.0, 10.0, 14.0, 13.0, 7.0, 8.0),
            EntryKind.LOWER_BREAKOUT,
        )
        self.assertIsNone(select_entry(11.0, 10.0, 12.0, 10.0, 9.0, 13.0, 9.0, 8.0))

    def test_each_entry_kind_keeps_its_matching_exit(self) -> None:
        self.assertTrue(should_exit(EntryKind.CROSSOVER, 11.0, 10.0, 9.0, 10.0, 12.0))
        self.assertFalse(should_exit(EntryKind.CROSSOVER, 11.0, 10.0, 12.0, 10.0, 20.0))
        self.assertTrue(should_exit(EntryKind.LOWER_BREAKOUT, 11.0, 10.0, 12.0, 10.0, 12.1))
        self.assertFalse(should_exit(EntryKind.LOWER_BREAKOUT, 11.0, 10.0, 12.0, 10.0, 12.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DynamicMomentumWeightedMaCrossoverConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        longest_warmup_hours = 2 * round(config.slow_period / ((1.0 + 5.0**0.5) / 2.0)) + config.slow_period
        self.assertGreaterEqual(config.warmup_days * 24, longest_warmup_hours)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dynamic_momentum_weighted_ma_crossover import strategy as strategy_module  # noqa: E402
from strategies.dynamic_momentum_weighted_ma_crossover.strategy import (  # noqa: E402
    DynamicMomentumWeightedMaCrossover,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = DynamicMomentumWeightedMaCrossover._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(order_fraction=0.01, max_total_exposure_fraction=0.012,
                        max_equivalent_leverage=10.0)
    stub.config.leverage = 1.0
    one = _size(stub)
    event = _event(capsys)
    stub.config.leverage = 5.0
    five = _size(stub)
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert five == pytest.approx(5 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-momentum-weighted-ma-crossover"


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


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), previous_fast=None, previous_slow=None,
        active_entry_kind=EntryKind.CROSSOVER if long else None,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_indicators=lambda bar: None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda kind, price: calls.append(("enter", kind, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(DynamicMomentumWeightedMaCrossover, name), stub))
    return stub, calls, state


def test_stop_loss_closes_reduce_only_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    DynamicMomentumWeightedMaCrossover.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    DynamicMomentumWeightedMaCrossover.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DynamicMomentumWeightedMaCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    DynamicMomentumWeightedMaCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True
    assert not [c for c in calls if c[0] in ("enter", "close")]
    state["pending"] = False
    DynamicMomentumWeightedMaCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicMomentumWeightedMaCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_period": 200},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicMomentumWeightedMaCrossover(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicMomentumWeightedMaCrossover(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # 1 SOL at the 75.065 USDT median daily close of the benchmark window.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == (
        pytest.approx(75.065))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
