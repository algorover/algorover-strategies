from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import ema_crossover_trailing_stop as strategy_package
from strategies.ema_crossover_trailing_stop.strategy import EmaCrossoverTrailingStopStrategy
from strategies.ema_crossover_trailing_stop.strategy import EmaCrossoverTrailingStopStrategyConfig
from strategies.ema_crossover_trailing_stop.strategy import crossover_signal
from strategies.ema_crossover_trailing_stop.strategy import long_trailing_stop_hit
from strategies.ema_crossover_trailing_stop.strategy import update_long_highest_high


class SignalRulesTest(unittest.TestCase):
    def test_crossovers_preserve_direction(self) -> None:
        self.assertEqual(crossover_signal(9.0, 10.0, 11.0, 10.0), "LONG")
        self.assertEqual(crossover_signal(11.0, 10.0, 9.0, 10.0), "SHORT")
        self.assertIsNone(crossover_signal(9.0, 10.0, 9.5, 10.0))

    def test_long_high_water_mark_never_decreases(self) -> None:
        highest = update_long_highest_high(None, 100.0)
        highest = update_long_highest_high(highest, 105.0)
        highest = update_long_highest_high(highest, 103.0)
        self.assertEqual(highest, 105.0)

    def test_two_percent_long_trailing_stop(self) -> None:
        self.assertFalse(long_trailing_stop_hit(110.0, 108.0, 0.02))
        self.assertTrue(long_trailing_stop_hit(110.0, 107.8, 0.02))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = EmaCrossoverTrailingStopStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            trailing_stop_pct=0.02,
            warmup_days=1,
        )
        self.assertEqual((config.fast_length, config.slow_length), (9, 21))
        self.assertEqual(config.trailing_stop_pct, 0.02)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = EmaCrossoverTrailingStopStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreater(config.trailing_stop_pct, 0.0)
        self.assertLess(config.trailing_stop_pct, 1.0)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.slow_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "ema_crossover_trailing_stop",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "EmaCrossoverTrailingStopStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "EmaCrossoverTrailingStopStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["EmaCrossoverTrailingStopStrategy", "EmaCrossoverTrailingStopStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "ema-crossover-trailing-stop")
        self.assertTrue(payload["version"])


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_trailing_stop import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-crossover-trailing-stop"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaCrossoverTrailingStopStrategyConfig(**values)


def _sizing_stub(**overrides):
    cfg = dict(_preset()["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(current_equity=equity or stub.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaCrossoverTrailingStopStrategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 3.0])
def test_v3_sizing_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _sizing_stub(leverage=leverage, max_equivalent_leverage=leverage)
    quantity = _size(stub)
    cfg = stub.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved" and event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(stub, gross=cap)
    elif kind == "reservation":
        result = _size(stub, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_snapshot_and_no_balance_reads():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _preset_manifest_common(directionality: str) -> tuple[dict, dict]:
    preset, manifest = _preset(), _manifest()
    EmaCrossoverTrailingStopStrategy(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    assert profile["benchmark_directionality"] == directionality
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    return preset, manifest


# ----------------------------------------------------------- order-flow harness


def _bar_ns(*, low=99.0, high=101.0, close=100.0, open_=100.0, ts=0):
    return SimpleNamespace(bar_type="signal", ts_event=ts,
                           low=SimpleNamespace(as_double=lambda: low),
                           high=SimpleNamespace(as_double=lambda: high),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


def _world(side=None, avg=100.0, pending=False, positions=None, qty=1.0):
    return SimpleNamespace(
        side=side, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=side == "long", is_short=side == "short", avg_px_open=avg,
                             quantity=SimpleNamespace(as_double=lambda: qty))] if side else []),
    )


def _bind(stub, cls, world, calls):
    stub.id = "S-1"
    stub.signal_bar_type = "signal"
    stub.instrument = SimpleNamespace(multiplier=1.0, make_qty=lambda raw, round_down=False: raw,
                                      make_price=lambda raw: raw)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: world.side == "long",
                                     is_net_short=lambda i: world.side == "short")
    stub.cache = SimpleNamespace(positions_open=lambda **kw: list(world.positions),
                                 orders_open=lambda **kw: [object()] if world.pending else [],
                                 orders_inflight=lambda **kw: [])
    stub.cancel_all_orders = lambda i: calls.append(("cancel", i))
    stub.close_all_positions = lambda i, reduce_only: calls.append(("close", i, reduce_only))
    stub.submit_order = lambda order: calls.append(("submit", order))
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.order_factory = SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw),
                                         limit=lambda **kw: SimpleNamespace(**kw))
    for name, value in vars(cls).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
        elif isinstance(value, staticmethod):
            setattr(stub, name, value.__func__)
    return stub



_CROSS = {"LONG": ((9.0, 10.0), (11.0, 10.0)), "SHORT": ((11.0, 10.0), (9.0, 10.0)),
          None: ((11.0, 10.0), (11.0, 10.0))}


def _harness(*, side=None, avg=100.0, pending=False, positions=None, signal=None, ready=True):
    calls = []
    world = _world(side, avg, pending, positions)
    (pf, ps), (f, sl) = _CROSS[signal]
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="signal", stop_loss_pct=5.0,
                               trailing_stop_pct=0.02),
        _exit_pending=False, _pending_entry=None, previous_fast=pf, previous_slow=ps,
        tracked_position="LONG" if side == "long" else "FLAT", highest_high=None,
        fast=SimpleNamespace(update_raw=lambda x: None, initialized=ready, value=f),
        slow=SimpleNamespace(update_raw=lambda x: None, initialized=ready, value=sl))
    _bind(stub, EmaCrossoverTrailingStopStrategy, world, calls)
    stub._qty = Mock(return_value=3.0)
    return stub, calls, world


def _set_signal(stub, signal):
    (pf, ps), (f, sl) = _CROSS[signal]
    stub.previous_fast, stub.previous_slow = pf, ps
    stub.fast.value, stub.slow.value = f, sl


def test_v3_entry_sized_once_and_submitted():
    stub, calls, _ = _harness(signal="LONG")
    stub.on_bar(_bar_ns(close=100.0))
    stub._qty.assert_called_once_with(100.0)
    assert calls[0][0] == "submit" and calls[0][1].order_side == OrderSide.BUY
    stub2, calls2, _ = _harness(signal="SHORT")
    stub2.on_bar(_bar_ns(close=100.0))
    assert calls2[0][1].order_side == OrderSide.SELL


def test_v3_no_second_entry_while_positioned_or_pending():
    stub, calls, _ = _harness(side="long", signal="LONG")
    stub.on_bar(_bar_ns())
    stub2, calls2, _ = _harness(pending=True, signal="LONG")
    stub2.on_bar(_bar_ns())
    stub._qty.assert_not_called()
    stub2._qty.assert_not_called()
    assert calls == [] and calls2 == []


def test_v3_reversal_closes_first_and_opens_base_size_only_when_flat():
    stub, calls, world = _harness(side="short", avg=100.0, signal="LONG")
    stub.on_bar(_bar_ns(close=101.0))
    assert calls == [("close", "TEST", True)]
    stub._qty.assert_not_called()
    world.side, world.positions, world.pending = None, [], True
    stub.on_position_closed(object())
    stub._qty.assert_not_called()
    world.pending = False
    stub.on_position_closed(object())
    stub._qty.assert_called_once_with(101.0)
    assert calls[-1][0] == "submit" and calls[-1][1].order_side == OrderSide.BUY
    assert calls[-1][1].quantity == 3.0  # base size only, never base + abs(net)


def test_v3_stale_reversal_is_dropped_on_next_bar():
    stub, calls, world = _harness(side="long", avg=100.0, signal="SHORT")
    stub.on_bar(_bar_ns())
    _set_signal(stub, None)
    stub.on_bar(_bar_ns())
    world.side, world.positions = None, []
    stub.on_position_closed(object())
    stub._qty.assert_not_called()


def test_v3_long_trailing_stop_is_kept_and_reduce_only():
    stub, calls, _ = _harness(side="long", avg=100.0)
    stub.on_bar(_bar_ns(high=110.0, low=108.0, close=109.0))
    assert calls == []
    stub.on_bar(_bar_ns(high=109.0, low=107.8, close=108.0))
    assert calls == [("close", "TEST", True)]


@pytest.mark.parametrize("side,bar_kwargs,edge_kwargs", [
    ("long", {"low": 95.0, "high": 96.0}, {"low": 95.01, "high": 96.0}),
    ("short", {"high": 105.0}, {"high": 104.99}),
])
def test_v3_stop_from_average_fill_closes_reduce_only_and_latches(side, bar_kwargs, edge_kwargs):
    stub, calls, world = _harness(side=side, avg=100.0)
    stub.on_bar(_bar_ns(**edge_kwargs))
    assert calls == []
    _set_signal(stub, "LONG" if side == "short" else "SHORT")
    stub.on_bar(_bar_ns(**bar_kwargs))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True and stub._pending_entry is None
    calls.clear()
    world.side, world.positions, world.pending = None, [], True
    stub.on_bar(_bar_ns())  # flat but an order is still pending: keep latched, no entry
    assert calls == [("cancel", "TEST")] and stub._exit_pending is True
    world.pending = False
    stub.on_position_closed(object())
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_restart_position_without_recorded_state_is_protected_from_average_fill():
    # A restarted strategy has no high-water mark and cold EMAs; the stop uses avg_px_open.
    stub, calls, _ = _harness(side="short", avg=200.0, ready=False)
    stub.tracked_position = "FLAT"
    stub.on_bar(_bar_ns(low=205.0, high=210.0, close=208.0))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    stub._qty.assert_not_called()


def test_v3_net_position_without_strategy_position_record_is_closed():
    stub, calls, _ = _harness(side="long", positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", "TEST", True) in calls


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(side="long")
    stub.on_stop()
    assert calls[:2] == [("cancel", "TEST"), ("close", "TEST", True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.0005, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"trailing_stop_pct": 0.0005},
    {"trailing_stop_pct": 1.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossoverTrailingStopStrategy(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset_manifest_common("long_short")
    assert "order_quantity" not in preset["strategy"]
    assert manifest["execution_profile"]["shorting_supported"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["trailing_stop_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
