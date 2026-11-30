import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.eleven_moving_averages_crossover import ElevenMovingAveragesCrossover
from strategies.eleven_moving_averages_crossover import ElevenMovingAveragesCrossoverConfig
from strategies.eleven_moving_averages_crossover.strategy import _MovingAverageVariant


class ElevenMovingAveragesCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = ElevenMovingAveragesCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ElevenMovingAveragesCrossover(config)

        self.assertEqual(strategy.config.ma_type, "ZEMA")
        self.assertEqual(strategy.config.fast_length, 8)
        self.assertEqual(strategy.config.slow_length, 21)
        self.assertFalse(strategy.config.use_take_profit_long)
        self.assertFalse(strategy.config.use_stop_loss_short)

    def test_zema_matches_double_ema_formula(self):
        indicator = _MovingAverageVariant("ZEMA", 3)
        results = [indicator.update(value, 1.0) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]

        self.assertIsNone(results[3])
        self.assertAlmostEqual(results[4], 5.0)

    def test_all_moving_average_variants_produce_values(self):
        for ma_type in sorted(_MovingAverageVariant.SUPPORTED_TYPES):
            indicator = _MovingAverageVariant(ma_type, 4)
            result = None
            for value in range(1, 20):
                result = indicator.update(float(value), float(value + 1))
            self.assertIsNotNone(result, ma_type)

    def test_unknown_moving_average_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported moving average type"):
            _MovingAverageVariant("UNKNOWN", 8)

    def test_reset_recreates_indicator_state(self):
        config = ElevenMovingAveragesCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ElevenMovingAveragesCrossover(config)
        original_fast = strategy._fast

        strategy.on_reset()

        self.assertIsNot(strategy._fast, original_fast)
        self.assertIsNone(strategy._previous_fast)


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.eleven_moving_averages_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "eleven-moving-averages-crossover"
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
    return ElevenMovingAveragesCrossoverConfig(**values)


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
        result = ElevenMovingAveragesCrossover._quantity(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 5.0])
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


def _bar_ns(*, open_=100.0, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type="signal", volume=SimpleNamespace(as_double=lambda: 1.0),
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _harness(*, long=False, short=False, avg=100.0, pending=False, signals=(False, False),
             positions=None, prior_open=None):
    calls = []
    state = SimpleNamespace(
        long=long, short=short, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=long, is_short=short, avg_px_open=avg)] if long or short else []),
    )
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="signal", instrument=SimpleNamespace(make_price=lambda v: v),
        config=SimpleNamespace(instrument_id=INSTRUMENT, fill_stop_loss_pct=10.0,
                               take_profit_long_pct=3.0, take_profit_short_pct=30.0,
                               stop_loss_pct=3.0, use_take_profit_long=False,
                               use_take_profit_short=False, use_stop_loss_long=False,
                               use_stop_loss_short=False),
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None, _long_anchor=None, _short_anchor=None,
        _previous_open=prior_open, _previous_high=None, _previous_low=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.kind, order.order_side)),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
            stop_market=lambda **kw: SimpleNamespace(kind="stop_market", **kw),
        ),
    )
    for name, value in vars(ElevenMovingAveragesCrossover).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._advance = lambda bar: signals
    stub._quantity = Mock(return_value=3.0)
    return stub, calls, state


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _harness(long=True, signals=(False, True))
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub._quantity.assert_not_called()
    assert stub._deferred_entry == (OrderSide.SELL, 100.0, None)
    state.long, state.positions = False, []
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._quantity.assert_called_once_with(100.0)
    assert calls[-1] == ("submit", "market", OrderSide.SELL)


def test_v3_deferred_long_reversal_keeps_buy_stop_semantics():
    stub, calls, state = _harness(short=True, signals=(True, False), prior_open=104.0)
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("close", INSTRUMENT, True)]
    state.short, state.positions = False, []
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._quantity.assert_called_once_with(104.0)  # sized at the trigger price
    assert calls[-1] == ("submit", "stop_market", OrderSide.BUY)


def test_v3_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state = _harness(long=True, signals=(False, True))
    stub.on_bar(_bar_ns())
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))  # still long
    stub2, calls2, state2 = _harness(long=True, signals=(False, True))
    stub2.on_bar(_bar_ns())
    state2.long, state2.positions, state2.pending = False, [], True
    stub2.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._quantity.assert_not_called()
    stub2._quantity.assert_not_called()


def test_v3_flat_short_signal_sizes_market_entry_at_close():
    stub, calls, _ = _harness(signals=(False, True))
    stub.on_bar(_bar_ns(close=98.0))
    stub._quantity.assert_called_once_with(98.0)
    assert calls == [("submit", "market", OrderSide.SELL)]


def test_v3_fill_stop_from_average_fill_latches_without_reversal():
    stub, calls, state = _harness(long=True, avg=100.0)
    stub.on_bar(_bar_ns(low=90.01))
    assert calls == []
    stub.on_bar(_bar_ns(low=90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    stub._advance = lambda bar: (False, True)
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._quantity.assert_not_called()


def test_v3_short_fill_stop_uses_actual_average_fill():
    stub, calls, _ = _harness(short=True, avg=100.0)
    stub.on_bar(_bar_ns(high=109.99))
    assert calls == []
    stub.on_bar(_bar_ns(high=110.0))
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
    {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"fill_stop_loss_pct": 0.05},
    {"fill_stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        ElevenMovingAveragesCrossover(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    ElevenMovingAveragesCrossover(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "order_quantity" not in strategy
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["fill_stop_loss_pct"]["constraints"]["minimum"] > 0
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
    # Legacy 1 HYPE x 61.133 USDT median daily close / 100000 USDT at 1x.
    assert strategy["order_fraction"] == pytest.approx(1.0 * 61.133 / 100000.0)
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
