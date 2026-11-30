from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_pressure_quantitative_trading_strategy.strategy import (
    DualPressureQuantitativeTradingStrategy,
)
from strategies.dual_pressure_quantitative_trading_strategy.strategy import (
    DualPressureQuantitativeTradingStrategyConfig,
)
from strategies.dual_pressure_quantitative_trading_strategy.strategy import _source_signals


class DualPressureStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualPressureQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stoch_k_period=14,
            stoch_d_period=3,
            overbought=80.0,
            oversold=20.0,
            fast_ema_period=14,
            slow_ema_period=23,
            trend_ema_period=40,
            volume_period=20,
            volume_factor=1.8,
            stop_loss_pct=6.0,
        )
        strategy = DualPressureQuantitativeTradingStrategy(config)
        self.assertEqual(strategy.config.order_fraction, 1.0)
        self.assertEqual(strategy.config.warmup_days, 2)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"]
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualPressureQuantitativeTradingStrategyConfig(**strategy_values)
        self.assertIsNotNone(DualPressureQuantitativeTradingStrategy(config))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_volume_stochastic_buy_preserves_source_direction(self) -> None:
        buy, sell = _source_signals(
            previous_k=10.0,
            previous_d=11.0,
            prior_k=9.0,
            prior_d=12.0,
            k=13.0,
            d=12.0,
            previous_fast_ema=99.0,
            previous_slow_ema=100.0,
            fast_ema=99.5,
            slow_ema=100.2,
            open_price=100.0,
            close_price=101.0,
            volume=180.0,
            average_volume=100.0,
            oversold=20.0,
            overbought=80.0,
            volume_factor=1.8,
            was_in_middle_zone=False,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

    def test_ema_death_cross_generates_exit(self) -> None:
        buy, sell = _source_signals(
            previous_k=50.0,
            previous_d=49.0,
            prior_k=48.0,
            prior_d=47.0,
            k=51.0,
            d=50.0,
            previous_fast_ema=101.0,
            previous_slow_ema=100.0,
            fast_ema=99.0,
            slow_ema=100.0,
            open_price=100.0,
            close_price=99.0,
            volume=100.0,
            average_volume=100.0,
            oversold=20.0,
            overbought=80.0,
            volume_factor=1.8,
            was_in_middle_zone=True,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_pressure_quantitative_trading_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualPressureQuantitativeTradingStrategy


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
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
    return DualPressureQuantitativeTradingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


INSTRUMENT = "SOLUSDT-PERP.BINANCE"


def _act_stub(*, long=False, pending=False, already_bought=False):
    calls = []
    state = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        _exit_pending=False, _already_bought=already_bought, _stop_price=94.0,
        _was_in_middle_zone=True,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    stub._latch_exit = MethodType(CLS._latch_exit, stub)
    return stub, calls, state


def test_sell_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _act_stub(long=True, already_bought=True)
    CLS._act(stub, buy=False, sell=True, close_price=93.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._already_bought is False
    # Still long on the next bar: keep closing, never enter even on a buy signal.
    CLS._act(stub, buy=True, sell=False, close_price=93.0)
    assert calls[-1] == ("close", INSTRUMENT, True)
    state["long"] = False
    state["pending"] = True
    CLS._act(stub, buy=True, sell=False, close_price=93.0)
    assert stub._exit_pending is True
    state["pending"] = False
    CLS._act(stub, buy=True, sell=False, close_price=93.0)
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    CLS._act(stub, buy=True, sell=False, close_price=93.0)
    assert calls[-1] == ("enter", 93.0)


def test_buy_never_adds_while_in_position_or_pending():
    stub, calls, _ = _act_stub(long=True, already_bought=True)
    CLS._act(stub, buy=True, sell=False, close_price=100.0)
    stub2, calls2, _ = _act_stub(pending=True)
    CLS._act(stub2, buy=True, sell=False, close_price=100.0)
    assert calls == [] and calls2 == []


def test_position_without_entry_record_is_closed():
    stub, calls, _ = _act_stub(long=True, already_bought=False)
    CLS._act(stub, buy=False, sell=False, close_price=100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
