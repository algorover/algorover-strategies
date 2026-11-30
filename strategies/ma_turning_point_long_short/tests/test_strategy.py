from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ma_turning_point_long_short.strategy import MATurningPointLongShortConfig
from strategies.ma_turning_point_long_short.strategy import TurningSignal
from strategies.ma_turning_point_long_short.strategy import rate_of_change
from strategies.ma_turning_point_long_short.strategy import selected_price
from strategies.ma_turning_point_long_short.strategy import update_turning_state


class MATurningPointLongShortTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = MATurningPointLongShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            price_source="close",
            ma_period=25,
            ma_type="SMA",
            lookback=1,
            min_slope_magnitude=2.5,
            warmup_days=30,
        )

        self.assertEqual(config.ma_period, 25)
        self.assertEqual(config.price_source, "close")
        self.assertEqual(config.ma_type, "SMA")
        self.assertEqual(config.lookback, 1)
        self.assertEqual(config.min_slope_magnitude, 2.5)

    def test_rate_of_change_uses_pine_percentage_units(self) -> None:
        self.assertAlmostEqual(rate_of_change(101.0, 100.0), 1.0)
        self.assertIsNone(rate_of_change(1.0, 0.0))

    def test_supported_price_sources_match_pine_formulas(self) -> None:
        values = (10.0, 14.0, 8.0, 12.0)
        self.assertEqual(selected_price(*values, "close"), 12.0)
        self.assertEqual(selected_price(*values, "hl2"), 11.0)
        self.assertEqual(selected_price(*values, "hlc3"), 34.0 / 3.0)
        self.assertEqual(selected_price(*values, "hlcc4"), 11.5)
        self.assertEqual(selected_price(*values, "ohlc4"), 11.0)

    def test_down_then_up_transition_emits_long(self) -> None:
        up, down, signal = update_turning_state(0.0, -0.03, 0.025, False, False)
        self.assertEqual((up, down, signal), (False, True, None))

        up, down, signal = update_turning_state(-0.03, 0.03, 0.025, up, down)
        self.assertEqual((up, down, signal), (True, False, TurningSignal.LONG))

    def test_up_then_down_transition_emits_short(self) -> None:
        up, down, signal = update_turning_state(0.0, 0.03, 0.025, False, False)
        self.assertEqual((up, down, signal), (True, False, None))

        up, down, signal = update_turning_state(0.03, -0.03, 0.025, up, down)
        self.assertEqual((up, down, signal), (False, True, TurningSignal.SHORT))

    def test_no_threshold_crossing_preserves_state(self) -> None:
        result = update_turning_state(0.03, 0.04, 0.025, True, False)
        self.assertEqual(result, (True, False, None))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = MATurningPointLongShortConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            price_source=strategy["price_source"],
            ma_period=strategy["ma_period"],
            ma_type=strategy["ma_type"],
            lookback=strategy["lookback"],
            min_slope_magnitude=strategy["min_slope_magnitude"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(markets[0]["bar_type"], str(config.bar_type))
        self.assertGreater(config.ma_period, config.lookback)
        self.assertGreaterEqual(config.warmup_days, config.ma_period + config.lookback)



# ============================================================ V3 managed runtime

import ast
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ma_turning_point_long_short import strategy as strategy_module
from strategies.ma_turning_point_long_short.strategy import MATurningPointLongShort

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ma-turning-point-long-short"
INSTRUMENT = "TEST"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return MATurningPointLongShortConfig(**values)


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
        result = MATurningPointLongShort._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 5.0, 10.0])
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


def test_v3_preset_entry_meets_venue_minimum_notional():
    cfg = _preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    # Legacy 1 HYPE at the 2026-05-22..2026-08-20 median close 61.146 USDT.
    assert notional == pytest.approx(61.146)
    assert notional >= 5.0  # Binance USDT-M minimum notional


# ------------------------------------------------------------------ order path


def _bar_ns(*, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type="signal", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _harness(*, long=False, short=False, avg=100.0, pending=False, positions=None, signal=None):
    calls = []
    state = SimpleNamespace(
        long=long, short=short, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=long, is_short=short, avg_px_open=avg)] if long or short else []),
    )
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="signal", stop_loss_pct=10.0,
                               price_source="close"),
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.order_side)),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw)),
    )
    for name, value in vars(MATurningPointLongShort).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._process_price = lambda price, allow_entry: state.signal
    stub._selected_bar_price = lambda bar: 100.0
    state.signal = signal
    stub._qty = Mock(return_value=3.0)
    return stub, calls, state


def test_v3_flat_signal_opens_through_sizing():
    stub, calls, _ = _harness(signal=TurningSignal.LONG)
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("submit", OrderSide.BUY)]
    stub._qty.assert_called_once_with(100.0)


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _harness(long=True, signal=TurningSignal.SHORT)
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub._qty.assert_not_called()
    assert stub._deferred_entry == (TurningSignal.SHORT, 100.0)
    state.long, state.positions = False, []
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[2:] == [("submit", OrderSide.SELL)]
    assert stub._deferred_entry is None


def test_v3_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _harness(short=True, signal=TurningSignal.LONG)
    stub.on_bar(_bar_ns())
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))  # still short
    stub2, calls2, state2 = _harness(short=True, signal=TurningSignal.LONG)
    stub2.on_bar(_bar_ns())
    state2.short, state2.positions, state2.pending = False, [], True
    stub2.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._qty.assert_not_called()
    stub2._qty.assert_not_called()


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _harness(long=True, signal=TurningSignal.LONG)
    stub.on_bar(_bar_ns())
    assert calls == []
    stub._qty.assert_not_called()


def test_v3_no_entry_while_order_pending():
    stub, calls, _ = _harness(pending=True, signal=TurningSignal.LONG)
    stub.on_bar(_bar_ns())
    assert calls == []
    stub._qty.assert_not_called()


def test_v3_stop_from_average_fill_latches_until_flat():
    stub, calls, state = _harness(long=True, avg=100.0)
    stub.on_bar(_bar_ns(low=90.01))
    assert calls == []  # near miss
    stub.on_bar(_bar_ns(low=90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    calls.clear()
    state.signal = TurningSignal.SHORT
    stub.on_bar(_bar_ns())  # still open: keep closing, no entry
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_short_stop_uses_actual_average_fill():
    stub, calls, _ = _harness(short=True, avg=100.0)
    stub.on_bar(_bar_ns(high=109.99))
    assert calls == []
    stub.on_bar(_bar_ns(high=110.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_restart_position_without_state_is_protected_from_average_fill():
    # Fresh in-memory state with an open position: the stop comes from avg_px_open alone.
    stub, calls, _ = _harness(long=True, avg=100.0)
    assert stub._exit_pending is False and stub._deferred_entry is None
    stub.on_bar(_bar_ns(low=89.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _harness(long=True, positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", INSTRUMENT, True) in calls


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.on_stop()
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.2, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MATurningPointLongShort(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    MATurningPointLongShort(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "quantity" not in strategy
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    assert profile["benchmark_directionality"] == "long_short"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
