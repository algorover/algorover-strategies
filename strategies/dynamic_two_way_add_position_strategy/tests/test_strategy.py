from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_two_way_add_position_strategy import __all__
from strategies.dynamic_two_way_add_position_strategy.strategy import DynamicTwoWayAddPositionStrategyConfig
from strategies.dynamic_two_way_add_position_strategy.strategy import GavadSignalModel
from strategies.dynamic_two_way_add_position_strategy.strategy import short_exit_decision
from strategies.dynamic_two_way_add_position_strategy.strategy import source_date_allows_entry


class GavadSignalModelTest(unittest.TestCase):
    def test_source_defaults_require_two_consecutive_positive_scaled_returns(self) -> None:
        model = GavadSignalModel(signal_threshold=6.0, multiplier=10000.0)
        self.assertIsNone(model.update(100.0))
        first = model.update(100.06)
        second = model.update(100.13)
        assert first is not None
        assert second is not None
        self.assertFalse(first.enter_short)
        self.assertTrue(second.enter_short)

    def test_negative_moves_do_not_create_the_disabled_long_direction(self) -> None:
        model = GavadSignalModel(signal_threshold=6.0, multiplier=10000.0)
        model.update(100.0)
        first = model.update(99.0)
        second = model.update(98.0)
        assert first is not None
        assert second is not None
        self.assertFalse(first.enter_short)
        self.assertFalse(second.enter_short)

    def test_non_breakout_resets_the_consecutive_state(self) -> None:
        model = GavadSignalModel(signal_threshold=6.0, multiplier=10000.0)
        model.update(100.0)
        model.update(100.1)
        middle = model.update(100.1)
        final = model.update(100.2)
        assert middle is not None
        assert final is not None
        self.assertFalse(middle.enter_short)
        self.assertFalse(final.enter_short)


class SourceLifecycleTest(unittest.TestCase):
    def test_date_gate_preserves_component_wise_pine_comparison(self) -> None:
        self.assertTrue(source_date_allows_entry(datetime(2026, 5, 20, tzinfo=timezone.utc), 2021, 1, 1))
        self.assertFalse(source_date_allows_entry(datetime(2026, 1, 1, tzinfo=timezone.utc), 2021, 5, 1))

    def test_short_exit_uses_instrument_ticks(self) -> None:
        self.assertEqual(short_exit_decision(100.0, 100.01, 99.97, 0.01, 3.0, 8.0), "PROFIT")
        self.assertEqual(short_exit_decision(100.0, 100.08, 99.99, 0.01, 3.0, 8.0), "LOSS")
        self.assertIsNone(short_exit_decision(100.0, 100.07, 99.98, 0.01, 3.0, 8.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_two_way_add_position_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy = defaults["strategy"]
        config = DynamicTwoWayAddPositionStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        self.assertEqual(str(config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(marketplace["slug"], "dynamic-two-way-add-position-strategy")



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_two_way_add_position_strategy import strategy as strategy_module  # noqa: E402
from strategies.dynamic_two_way_add_position_strategy.strategy import (  # noqa: E402
    DynamicTwoWayAddPositionStrategy,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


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
        result = DynamicTwoWayAddPositionStrategy._quantity(stub, 100.0)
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
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(36000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-two-way-add-position-strategy"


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


def _bar(high, low, close, ts=1_779_235_200_000_000_000):  # 2026-05-20
    wrap = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(high=wrap(high), low=wrap(low), close=wrap(close), ts_event=ts)


def _bar_stub(*, short=False, long=False, pending=False, enter_short=False,
              avg_px_open=100.0, positions=None):
    calls = []
    state = {"positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if (short or long) else [])
             if positions is None else positions, "pending": pending}
    cfg = {**_preset()["strategy"]}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg),
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        model=SimpleNamespace(update=lambda close: SimpleNamespace(enter_short=enter_short)),
        portfolio=SimpleNamespace(is_net_short=lambda i: short, is_net_long=lambda i: long,
                                  realized_pnl=lambda i: None),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_short_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_average_entry_price", "_exit_reason", "_realized_net_profit"):
        setattr(stub, name, MethodType(getattr(DynamicTwoWayAddPositionStrategy, name), stub))
    return stub, calls, state


def _run(stub, bar):
    DynamicTwoWayAddPositionStrategy._process_bar(stub, bar, allow_orders=True)


def test_flat_signal_submits_one_managed_short_entry():
    stub, calls, _ = _bar_stub(enter_short=True)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_no_add_while_short_or_entry_pending():
    stub, calls, _ = _bar_stub(short=True, enter_short=True)
    _run(stub, _bar(100.5, 99.9, 100.2))
    assert calls == []
    stub2, calls2, _ = _bar_stub(pending=True, enter_short=True)
    _run(stub2, _bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_loss_bracket_uses_actual_fill_and_latches_reduce_only_close():
    stub, calls, state = _bar_stub(short=True, enter_short=True, avg_px_open=100.0)
    _run(stub, _bar(100.79, 99.8, 100.0))
    assert calls == []
    _run(stub, _bar(100.8, 99.8, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    # Still pending after the position closed: keep latched, no entry.
    state["positions"] = []
    stub.portfolio.is_net_short = lambda i: False
    state["pending"] = True
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_profit_bracket_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, _bar(100.1, 99.7, 99.8))
    assert calls == [("cancel",), ("close", True)]


def test_unknown_entry_or_unexpected_long_is_closed():
    stub, calls, _ = _bar_stub(short=True, positions=[])
    _run(stub, _bar(100.1, 99.9, 100.0))
    assert ("close", True) in calls
    stub2, calls2, _ = _bar_stub(long=True, enter_short=True)
    _run(stub2, _bar(100.1, 99.9, 100.0))
    assert ("close", True) in calls2 and not [c for c in calls2 if c[0] == "enter"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicTwoWayAddPositionStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.02},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"loss_ticks": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicTwoWayAddPositionStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicTwoWayAddPositionStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy 0.05 BTC at median close 64319.05 over 2026-06-13..2026-09-10.
    assert strategy.config.order_fraction == pytest.approx(0.05 * 64319.05 / (36000 * 10), abs=1e-6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["loss_ticks"]["constraints"]["minimum"] == strategy_module.MIN_LOSS_TICKS
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_sell_side_is_the_only_opening():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    sides = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and isinstance(n.value, ast.Name) and n.value.id == "OrderSide"}
    assert sides == {"SELL"}
    assert OrderSide.SELL
