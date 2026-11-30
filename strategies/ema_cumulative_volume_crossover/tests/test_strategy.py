import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.ema_cumulative_volume_crossover import EmaCumulativeVolumeCrossover
from strategies.ema_cumulative_volume_crossover import EmaCumulativeVolumeCrossoverConfig
from strategies.ema_cumulative_volume_crossover.strategy import _SignalState


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EmaCumulativeVolumeCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            ema_length=50,
            cumulative_period=100,
            stop_loss_pct=8.0,
            take_partial_profits=False,
            trade_direction="LONG",
            warmup_days=9,
        )
        strategy = EmaCumulativeVolumeCrossover(config)
        self.assertEqual(strategy.trade_direction, "LONG")
        self.assertEqual(config.cumulative_period, 100)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy(
            "ema_cumulative_volume_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.cumulative_period)

    def test_long_crossover_uses_ema_and_rolling_vwap(self):
        state = _SignalState(ema_length=2, cumulative_period=2)
        state.update(10.0, 10.0, 10.0, 10.0, 1.0)
        state.update(12.0, 12.0, 12.0, 12.0, 10.0)
        snapshot = state.update(14.0, 14.0, 14.0, 14.0, 1.0)
        self.assertTrue(snapshot.long_entry)
        self.assertFalse(snapshot.long_exit)

    def test_short_entry_preserves_two_bearish_bar_pattern(self):
        state = _SignalState(ema_length=10, cumulative_period=2)
        for _ in range(9):
            state.update(30.0, 30.0, 30.0, 30.0, 1.0)
        state.update(22.0, 23.0, 20.0, 20.0, 1.0)
        snapshot = state.update(20.0, 23.0, 18.0, 19.0, 1.0)
        self.assertTrue(snapshot.short_entry)

    def test_discovery_exposes_one_strategy_pair(self):
        descriptor = resolve_strategy(
            "ema_cumulative_volume_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaCumulativeVolumeCrossover)
        self.assertIs(descriptor.config_cls, EmaCumulativeVolumeCrossoverConfig)


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_cumulative_volume_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-cumulative-volume-crossover"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaCumulativeVolumeCrossoverConfig(**values)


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
        result = EmaCumulativeVolumeCrossover._entry_quantity(stub, price)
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
    EmaCumulativeVolumeCrossover(_config())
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



def _snap(**kw):
    values = dict(ema=100.0, rolling_vwap=100.0, long_entry=False, long_exit=False,
                  short_entry=False, short_exit=False, close_crossed_below_ema=False)
    values.update(kw)
    return SimpleNamespace(**values)


def _harness(*, side=None, avg=100.0, pending=False, positions=None, snap=None, direction="LONG",
             partial=False):
    calls = []
    world = _world(side, avg, pending, positions, qty=3.0)
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=8.0,
                                                  take_partial_profits=partial),
                           trade_direction=direction, _exit_pending=False)
    _bind(stub, EmaCumulativeVolumeCrossover, world, calls)
    stub._update_signals = lambda bar: snap if snap is not None else _snap()
    stub._entry_quantity = Mock(return_value=3.0)
    return stub, calls, world


def test_v3_entry_sized_once_in_selected_direction():
    stub, calls, _ = _harness(snap=_snap(long_entry=True))
    stub.on_bar(_bar_ns(close=100.0))
    stub._entry_quantity.assert_called_once_with(100.0)
    assert calls[0][0] == "submit" and calls[0][1].order_side == OrderSide.BUY
    stub2, calls2, _ = _harness(snap=_snap(short_entry=True), direction="SHORT")
    stub2.on_bar(_bar_ns(close=100.0))
    assert calls2[0][1].order_side == OrderSide.SELL


def test_v3_no_second_entry_while_positioned_or_pending():
    stub, calls, _ = _harness(side="long", snap=_snap(long_entry=True))
    stub.on_bar(_bar_ns())
    stub2, calls2, _ = _harness(pending=True, snap=_snap(long_entry=True))
    stub2.on_bar(_bar_ns())
    stub._entry_quantity.assert_not_called()
    stub2._entry_quantity.assert_not_called()
    assert calls == [] and calls2 == []


@pytest.mark.parametrize("side,close,edge", [("long", 91.99, 92.0), ("short", 108.01, 108.0)])
def test_v3_close_stop_from_average_fill_closes_reduce_only_and_latches(side, close, edge):
    stub, calls, world = _harness(side=side, avg=100.0)
    stub.on_bar(_bar_ns(close=edge, low=50.0, high=150.0))
    assert calls == []
    stub._update_signals = lambda bar: _snap(long_entry=True, short_entry=True)
    stub.on_bar(_bar_ns(close=close))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    calls.clear()
    world.side, world.positions, world.pending = None, [], True
    stub.on_bar(_bar_ns())  # flat but an order is still pending: keep latched, no entry
    assert calls == [("cancel", "TEST")] and stub._exit_pending is True
    world.pending = False
    stub.on_position_closed(object())
    assert stub._exit_pending is False
    stub._entry_quantity.assert_not_called()


def test_v3_restart_position_without_recorded_state_is_protected_from_average_fill():
    # After restart the rolling VWAP is not ready yet; the stop still uses avg_px_open.
    stub, calls, _ = _harness(side="long", avg=200.0, snap=_snap(ema=None, rolling_vwap=None))
    stub.on_bar(_bar_ns(close=183.0))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    stub._entry_quantity.assert_not_called()


def test_v3_net_position_without_strategy_position_record_is_closed():
    stub, calls, _ = _harness(side="long", positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", "TEST", True) in calls


def test_v3_signal_exit_and_partial_reduction_use_actual_position_reduce_only():
    stub, calls, _ = _harness(side="long", snap=_snap(long_exit=True))
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("close", "TEST", True)]
    stub2, calls2, _ = _harness(side="long", partial=True, snap=_snap(close_crossed_below_ema=True))
    stub2.on_bar(_bar_ns(close=110.0))
    order = calls2[0][1]
    assert order.reduce_only is True and order.order_side == OrderSide.SELL
    assert order.quantity == pytest.approx(1.0)
    stub2._entry_quantity.assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(side="long")
    stub.on_stop()
    assert calls[:2] == [("cancel", "TEST"), ("close", "TEST", True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"trade_direction": "BOTH"},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCumulativeVolumeCrossover(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset_manifest_common("long_only")
    assert "risk_capital_pct" not in preset["strategy"]
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["execution_profile"]["shorting_supported"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"


if __name__ == "__main__":
    unittest.main()
