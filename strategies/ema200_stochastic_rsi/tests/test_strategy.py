from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema200_stochastic_rsi.strategy import Ema200StochasticRsi
from strategies.ema200_stochastic_rsi.strategy import Ema200StochasticRsiConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Ema200StochasticRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = Ema200StochasticRsi(self.config)

    def test_source_defaults(self) -> None:
        self.assertEqual(self.config.ema_period, 200)
        self.assertEqual(self.config.rsi_period, 14)
        self.assertEqual(self.config.atr_multiple, 2.0)
        self.assertEqual(self.config.reward_risk_ratio, 1.5)
        self.assertEqual(self.config.shadow_ratio_pct, 20.0)
        self.assertEqual(self.config.key_candle_change_pct, 0.5)

    def test_long_signal_preserves_source_direction(self) -> None:
        direction = self.strategy._signal_direction(
            current=(100.0, 101.0, 99.5, 100.8),
            previous=(99.0, 100.5, 98.5, 100.0),
            ema=98.0,
            previous_k=10.0,
            previous_d=12.0,
            current_k=16.0,
            current_d=14.0,
        )
        self.assertEqual(direction, 1)

    def test_short_signal_preserves_source_formula(self) -> None:
        direction = self.strategy._signal_direction(
            current=(100.0, 100.1, 98.5, 99.0),
            previous=(101.0, 101.5, 99.0, 100.0),
            ema=102.0,
            previous_k=90.0,
            previous_d=88.0,
            current_k=84.0,
            current_d=86.0,
        )
        self.assertEqual(direction, -1)

    def test_signal_rejects_missing_cross(self) -> None:
        direction = self.strategy._signal_direction(
            current=(100.0, 101.0, 99.5, 100.8),
            previous=(99.0, 100.5, 98.5, 100.0),
            ema=98.0,
            previous_k=13.0,
            previous_d=12.0,
            current_k=16.0,
            current_d=14.0,
        )
        self.assertEqual(direction, 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "ema200_stochastic_rsi", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, Ema200StochasticRsi)
        self.assertIs(descriptor.config_cls, Ema200StochasticRsiConfig)


# ============================================================ V3 managed runtime

import ast
import json
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema200_stochastic_rsi import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema200-stochastic-rsi"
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
    return Ema200StochasticRsiConfig(**values)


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
        result = Ema200StochasticRsi._quantity(stub, price)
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


def _harness(*, long=False, short=False, avg=100.0, pending=False, direction=0, positions=None):
    calls = []
    state = SimpleNamespace(
        long=long, short=short, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=long, is_short=short, avg_px_open=avg)] if long or short else []),
    )
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None, _previous_bar=None, _k_values=[],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.order_side)),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw)),
    )
    for name, value in vars(Ema200StochasticRsi).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._update_indicators = lambda close: None
    stub._current_d = lambda: None
    # Force a signal: bypass indicator warm-up by patching the direction source.
    stub._quantity = Mock(return_value=3.0)

    def run_bar(high=101.0, low=99.0, close=100.0):
        stub._k_values = [50.0]
        stub._current_d = lambda: 50.0
        stub._ema = 100.0
        stub._previous_bar = (100.0, 101.0, 99.0, 100.0)
        stub._signal_direction = lambda **kw: direction
        bar = SimpleNamespace(open=SimpleNamespace(as_double=lambda: close),
                              high=SimpleNamespace(as_double=lambda: high),
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        stub._process_bar(bar, trade=True)

    return stub, calls, state, run_bar


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state, run_bar = _harness(short=True, direction=1)
    run_bar(close=100.0)
    assert calls == [("close", INSTRUMENT, True)]
    stub._quantity.assert_not_called()
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state.short, state.positions = False, []
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._quantity.assert_called_once_with(100.0)
    assert calls[-1] == ("submit", OrderSide.BUY) and stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state, run_bar = _harness(long=True, direction=-1)
    run_bar()
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))  # still long
    stub2, calls2, state2, run_bar2 = _harness(long=True, direction=-1)
    run_bar2()
    state2.long, state2.positions, state2.pending = False, [], True
    stub2.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._quantity.assert_not_called()
    stub2._quantity.assert_not_called()


def test_v3_same_side_signal_does_not_add():
    stub, calls, _, run_bar = _harness(long=True, direction=1)
    run_bar()
    assert calls == []
    stub._quantity.assert_not_called()


def test_v3_long_stop_from_average_fill_latches_without_reversal():
    stub, calls, state, run_bar = _harness(long=True, avg=100.0, direction=-1)
    run_bar(low=90.01, close=95.0)
    assert calls == [("close", INSTRUMENT, True)]  # reversal close only, not a stop
    calls.clear()
    stub._deferred_entry = None
    run_bar(low=90.0, close=95.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    run_bar()
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._quantity.assert_not_called()


def test_v3_short_stop_uses_actual_average_fill():
    stub, calls, _, run_bar = _harness(short=True, avg=100.0)
    run_bar(high=109.99)
    assert calls == []
    run_bar(high=110.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _, run_bar = _harness(long=True, positions=[])
    run_bar()
    assert ("close", INSTRUMENT, True) in calls


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _, _ = _harness(long=True)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.config.bar_type = "signal"
    stub.on_stop()
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema200StochasticRsi(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    Ema200StochasticRsi(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "order_cash" not in strategy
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
    assert manifest["taxonomy"]["directionality"] == "long_short"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
