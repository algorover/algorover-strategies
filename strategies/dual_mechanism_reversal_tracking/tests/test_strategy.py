from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_mechanism_reversal_tracking import __all__
from strategies.dual_mechanism_reversal_tracking.strategy import DualMechanismReversalTracking
from strategies.dual_mechanism_reversal_tracking.strategy import DualMechanismReversalTrackingConfig
from strategies.dual_mechanism_reversal_tracking.strategy import DualMechanismSignalState


class DualMechanismSignalStateTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMechanismReversalTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            ema_length=255,
        )
        self.assertEqual(
            (config.length, config.k_smoothing, config.d_length, config.level, config.ema_length),
            (14, 1, 3, 50.0, 255),
        )

    def test_reversal_position_preserves_source_direction_and_state(self) -> None:
        long_position = DualMechanismSignalState.next_reversal_position(
            close_two_ago=8.0,
            previous_close=9.0,
            close=10.0,
            fast=60.0,
            slow=65.0,
            level=50.0,
            previous_position=-1,
        )
        short_position = DualMechanismSignalState.next_reversal_position(
            close_two_ago=12.0,
            previous_close=11.0,
            close=10.0,
            fast=40.0,
            slow=35.0,
            level=50.0,
            previous_position=1,
        )
        unchanged = DualMechanismSignalState.next_reversal_position(
            close_two_ago=10.0,
            previous_close=9.0,
            close=10.0,
            fast=60.0,
            slow=65.0,
            level=50.0,
            previous_position=-1,
        )
        self.assertEqual((long_position, short_position, unchanged), (1, -1, -1))

    def test_combined_signal_flattens_unless_both_states_agree(self) -> None:
        self.assertEqual(DualMechanismSignalState.combine_positions(1, 1), "LONG")
        self.assertEqual(DualMechanismSignalState.combine_positions(-1, -1), "SHORT")
        self.assertEqual(DualMechanismSignalState.combine_positions(1, -1), "FLAT")
        self.assertEqual(DualMechanismSignalState.combine_positions(0, 1), "FLAT")

    def test_positive_volume_index_changes_only_on_higher_volume(self) -> None:
        state = DualMechanismSignalState(
            length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            ema_length=3,
        )
        state.update(high=11.0, low=9.0, close=10.0, volume=100.0)
        state.update(high=12.0, low=10.0, close=11.0, volume=90.0)
        self.assertEqual(state.pvi, 0.0)
        state.update(high=13.0, low=11.0, close=12.0, volume=120.0)
        self.assertAlmostEqual(state.pvi, 100.0 / 11.0)
        self.assertEqual(state.pvi_position, 1)

    def test_reset_removes_all_indicator_history(self) -> None:
        state = DualMechanismSignalState(
            length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            ema_length=3,
        )
        state.update(high=11.0, low=9.0, close=10.0, volume=100.0)
        state.reset()
        self.assertEqual((len(state.closes), state.pvi, state.pvi_ema), (0, 0.0, None))

    def test_invalid_bar_is_rejected(self) -> None:
        state = DualMechanismSignalState(
            length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            ema_length=3,
        )
        with self.assertRaisesRegex(ValueError, "internally consistent"):
            state.update(high=9.0, low=10.0, close=9.5, volume=1.0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["DualMechanismReversalTracking", "DualMechanismReversalTrackingConfig"],
        )
        self.assertTrue(issubclass(DualMechanismReversalTrackingConfig, StrategyConfig))
        self.assertTrue(issubclass(DualMechanismReversalTracking, Strategy))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = DualMechanismReversalTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            length=strategy["length"],
            k_smoothing=strategy["k_smoothing"],
            d_length=strategy["d_length"],
            level=strategy["level"],
            ema_length=strategy["ema_length"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            order_fraction=strategy["order_fraction"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.ema_length)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_mechanism_reversal_tracking import strategy as strategy_module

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
        result = DualMechanismReversalTracking._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=20.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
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
    return DualMechanismReversalTrackingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMechanismReversalTracking(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy 1 BTC at the benchmark-window median close 63924.6 on 100000 x 10.
    assert strategy.config.order_fraction == pytest.approx(63924.6 / (100000.0 * 10.0))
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


def test_local_discovery():
    resolved = resolve_strategy(
        "dual_mechanism_reversal_tracking", strategies_root=Path(__file__).resolve().parents[2],
    )
    assert resolved.strategy_cls is DualMechanismReversalTracking
    assert resolved.config_cls is DualMechanismReversalTrackingConfig


INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _bar_stub(*, long=False, short=False, pending=False, action="FLAT", avg_px_open=100.0,
              open_positions=None):
    calls = []
    holder = {"long": long, "short": short, "pending": pending,
              "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else [])
              if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0),
        signals=SimpleNamespace(update=lambda **kw: holder["action"]),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"],
                                  is_net_short=lambda i: holder["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_action=None,
        _has_pending_orders=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    holder["action"] = action
    for name in ("_process_bar", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(DualMechanismReversalTracking, name), stub))
    return stub, calls, holder


def _bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(high=value(high), low=value(low), close=value(close), volume=value(1.0))


def test_stop_loss_latches_reduce_only_close_and_blocks_same_side():
    stub, calls, holder = _bar_stub(long=True, action="LONG")
    stub._process_bar(_bar(101.0, 92.01, 95.0), allow_orders=True)
    assert calls == []
    stub._process_bar(_bar(101.0, 92.0, 95.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], pending=True)
    stub._process_bar(_bar(101.0, 92.0, 95.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    stub._process_bar(_bar(101.0, 92.0, 95.0), allow_orders=True)
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    holder["action"] = "FLAT"
    stub._process_bar(_bar(101.0, 92.0, 95.0), allow_orders=True)
    holder["action"] = "LONG"
    stub._process_bar(_bar(101.0, 92.0, 95.0), allow_orders=True)
    assert calls[-1] == ("enter", OrderSide.BUY, 95.0)


def test_short_stop_uses_high_from_actual_entry():
    stub, calls, _ = _bar_stub(short=True, action="SHORT")
    stub._process_bar(_bar(107.99, 99.0, 100.0), allow_orders=True)
    assert calls == []
    stub._process_bar(_bar(108.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, action="LONG", open_positions=[])
    stub._process_bar(_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert ("close", INSTRUMENT, True) in calls


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, holder = _bar_stub(long=True, action="SHORT")
    stub._process_bar(_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"]
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub.on_position_closed(event)  # still open: no entry, deferral consumed
    assert not [c for c in calls if c[0] == "enter"]
    stub._process_bar(_bar(101.0, 99.0, 100.0), allow_orders=True)
    holder.update(long=False, positions=[])
    stub.on_position_closed(event)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_disagreement_flattens_reduce_only():
    stub, calls, _ = _bar_stub(long=True, action="FLAT")
    stub._process_bar(_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMechanismReversalTracking(_config(**overrides))
