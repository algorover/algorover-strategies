from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.momentum_moving_average_consolidation as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_moving_average_consolidation.strategy import ExitSignals
from strategies.momentum_moving_average_consolidation.strategy import IndicatorValues
from strategies.momentum_moving_average_consolidation.strategy import (
    MomentumMovingAverageConsolidationConfig,
)
from strategies.momentum_moving_average_consolidation.strategy import exit_signals
from strategies.momentum_moving_average_consolidation.strategy import hull_moving_average
from strategies.momentum_moving_average_consolidation.strategy import next_stop_price
from strategies.momentum_moving_average_consolidation.strategy import should_add
from strategies.momentum_moving_average_consolidation.strategy import should_enter


def values(**overrides: float) -> IndicatorValues:
    """Return a compact indicator fixture with explicit overrides."""
    fields = {
        "ema": 100.0,
        "ema_one_bar_ago": 100.0,
        "hma": 99.0,
        "hma_one_bar_ago": 101.0,
        "hma_two_bars_ago": 98.0,
        "rsi": 50.0,
        "rsi_one_bar_ago": 45.0,
    }
    fields.update(overrides)
    return IndicatorValues(**fields)


class SignalRulesTest(unittest.TestCase):
    def test_entry_preserves_below_ema_rising_hma_direction(self) -> None:
        self.assertTrue(should_enter(0.5, values()))
        self.assertFalse(should_enter(1.0, values()))
        self.assertFalse(should_enter(0.0, values(hma=101.0)))
        self.assertFalse(should_enter(0.0, values(rsi=70.0)))

    def test_add_requires_loss_and_rsi_cross_above_30_or_40(self) -> None:
        self.assertTrue(
            should_add(1.2, 90.0, 100.0, values(rsi=31.0, rsi_one_bar_ago=29.0))
        )
        self.assertTrue(
            should_add(1.2, 90.0, 100.0, values(rsi=41.0, rsi_one_bar_ago=39.0))
        )
        self.assertFalse(
            should_add(0.9, 90.0, 100.0, values(rsi=31.0, rsi_one_bar_ago=29.0))
        )
        self.assertFalse(
            should_add(1.2, 101.0, 100.0, values(rsi=31.0, rsi_one_bar_ago=29.0))
        )

    def test_stop_updates_only_for_more_than_one_unit_on_rising_profit_bar(self) -> None:
        updated = next_stop_price(
            70.0,
            position_size=1.2,
            current_open=105.0,
            current_close=110.0,
            previous_close=106.0,
            average_entry_price=100.0,
            stop_loss_percent=8.0,
        )
        self.assertAlmostEqual(updated, 97.52)
        self.assertEqual(
            next_stop_price(
                70.0,
                position_size=1.0,
                current_open=105.0,
                current_close=110.0,
                previous_close=106.0,
                average_entry_price=100.0,
                stop_loss_percent=8.0,
            ),
            0.0,
        )

    def test_exit_rules_preserve_cross_directions_and_profit_guards(self) -> None:
        signals = exit_signals(
            position_size=1.2,
            close=110.0,
            average_entry_price=100.0,
            stop_price=90.0,
            values=values(rsi=79.0, rsi_one_bar_ago=81.0),
            take_partial_profits=True,
        )
        self.assertEqual(signals, ExitSignals(partial=True, stop=False, hma_cross=True))
        losing_cross = exit_signals(
            position_size=1.2,
            close=95.0,
            average_entry_price=100.0,
            stop_price=90.0,
            values=values(),
            take_partial_profits=True,
        )
        self.assertFalse(losing_cross.hma_cross)


class IndicatorTest(unittest.TestCase):
    def test_hma_matches_direct_source_formula(self) -> None:
        closes = [float(value) for value in range(1, 15)]
        self.assertAlmostEqual(hull_moving_average(closes, 9) or 0.0, 14.0)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_defaults_with_explicit_config(self) -> None:
        config = MomentumMovingAverageConsolidationConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.moving_average_length, 200)
        self.assertEqual(config.rsi_length, 13)
        self.assertTrue(config.take_partial_profits)
        self.assertEqual(config.stop_loss_percent, 8.0)
        self.assertEqual(config.hard_stop_loss_pct, 10.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy = document["strategy"]
        config = MomentumMovingAverageConsolidationConfig(**strategy)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.moving_average_length)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "momentum_moving_average_consolidation",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumMovingAverageConsolidationConfig)
        self.assertIs(descriptor.strategy_cls, package.MomentumMovingAverageConsolidation)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_moving_average_consolidation import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumMovingAverageConsolidation
CfgCls = strategy_module.MomentumMovingAverageConsolidationConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=10.0))
    _event(capsys)
    assert one == pytest.approx(50000.0 * 5.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(50000.0 * 10.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-moving-average-consolidation"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.013},
    {"max_total_exposure_fraction": 1.2},
    {"hard_stop_loss_pct": 100.0},
    {"stop_loss_percent": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Legacy fixed 5000 USDT order notional per leg.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(5000.0)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_percent", "hard_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction  # Explicit ladder test cap.
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=2 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg, reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, size=0.0, avg=100.0, pending=False, entry_count=0, bars=3):
    calls = []
    state = {"size": size, "avg": avg if size else 0.0, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), stop_price=0.0,
        entry_count=entry_count, bars=[None] * bars, _exit_pending=False,
        _position_state=lambda: (state["size"], state["avg"]),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_partial_close=lambda size: calls.append(("partial", size)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"])),
    )
    for name in ("_latch_exit", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(low, close):
    return SimpleNamespace(bar_type="BT", open=SimpleNamespace(as_double=lambda: close),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar, *, enter=False, add=False, exits=None):
    fake = values()
    with patch.object(strategy_module, "indicator_values", return_value=fake), \
            patch.object(strategy_module, "should_enter", return_value=enter), \
            patch.object(strategy_module, "should_add", return_value=add), \
            patch.object(strategy_module, "exit_signals",
                         return_value=exits or ExitSignals(False, False, False)), \
            patch.object(strategy_module, "next_stop_price", return_value=0.0):
        stub.bars = [SimpleNamespace(close=SimpleNamespace(as_double=lambda: 100.0))] * 3
        Cls.on_bar(stub, bar)


def test_entry_and_add_each_size_separately_up_to_two_legs():
    stub, calls, state = _bar_stub()
    _run(stub, _bar(99.0, 100.0), enter=True)
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY)] and stub.entry_count == 1
    state.update(size=2.0, avg=100.0)
    _run(stub, _bar(97.0, 98.0), add=True)
    assert calls[-2:] == [("size", 98.0), ("submit", OrderSide.BUY)] and stub.entry_count == 2
    _run(stub, _bar(96.5, 97.0), add=True, enter=True)
    assert len([c for c in calls if c[0] == "size"]) == 2


def test_hard_stop_from_average_entry_latches_until_flat():
    stub, calls, state = _bar_stub(size=2.0, avg=100.0, entry_count=1)
    _run(stub, _bar(90.01, 95.0))
    assert calls == []
    _run(stub, _bar(90.0, 95.0), enter=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(size=0.0, avg=0.0, pending=True)
    _run(stub, _bar(94.0, 95.0), enter=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "size"]
    state["pending"] = False
    _run(stub, _bar(94.0, 95.0), enter=True)
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


def test_source_trailing_or_hma_exit_latches_reduce_only():
    stub, calls, _ = _bar_stub(size=2.0, avg=100.0, entry_count=1)
    _run(stub, _bar(99.0, 100.0), add=True, exits=ExitSignals(False, True, False))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restored_position_without_entry_count_is_not_added_to():
    stub, calls, _ = _bar_stub(size=2.0, avg=100.0, entry_count=0)
    _run(stub, _bar(99.0, 99.5), add=True, enter=True)
    assert stub.entry_count == 2
    assert calls == []


def test_restart_without_average_entry_is_closed():
    stub, calls, _ = _bar_stub(size=2.0, avg=0.0, entry_count=1)
    stub._position_state = lambda: (2.0, 0.0)
    _run(stub, _bar(99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
