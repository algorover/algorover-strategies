from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.enums import OrderSide

import strategies.dynamic_stop_loss_elephant_bar as package
from strategies.dynamic_stop_loss_elephant_bar.strategy import (
    DynamicStopLossElephantBarConfig,
)
from strategies.dynamic_stop_loss_elephant_bar.strategy import elephant_bar_signal
from strategies.dynamic_stop_loss_elephant_bar.strategy import entry_exit_prices
from strategies.dynamic_stop_loss_elephant_bar.strategy import DynamicStopLossElephantBar
from strategies.dynamic_stop_loss_elephant_bar.strategy import ElephantBarSignal
from strategies.dynamic_stop_loss_elephant_bar import strategy as strategy_module


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_stop_loss_elephant_bar.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
StrategyCls = DynamicStopLossElephantBar
CONFIG_CLS = DynamicStopLossElephantBarConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-stop-loss-elephant-bar"
# Legacy hard-coded 1.0 ETH at the benchmark-window median close 1860.175 / 10000.
LEGACY_NOTIONAL = 1.0 * 1860.175 / 10000.0
STOP_PARAMS = ()
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
]


class DynamicStopLossElephantBarTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = DynamicStopLossElephantBarConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.num_bars, 15)
        self.assertEqual(config.valid_close_percent, 10.0)
        self.assertEqual(config.size_multiplier, 1.8)
        self.assertEqual(config.profit_multiplier, 1.8)
        self.assertEqual(config.warmup_days, 1)

    def test_signal_sma_includes_current_body_and_preserves_direction(self):
        bullish = elephant_bar_signal(
            open_price=100.0,
            high=121.0,
            low=99.0,
            close=120.0,
            body_sizes=(1.0,) * 14 + (20.0,),
            num_bars=15,
            valid_close_percent=10.0,
            size_multiplier=1.8,
        )
        bearish = elephant_bar_signal(
            open_price=120.0,
            high=121.0,
            low=99.0,
            close=100.0,
            body_sizes=(1.0,) * 14 + (20.0,),
            num_bars=15,
            valid_close_percent=10.0,
            size_multiplier=1.8,
        )

        self.assertTrue(bullish.buy)
        self.assertFalse(bullish.sell)
        self.assertFalse(bearish.buy)
        self.assertTrue(bearish.sell)

    def test_signal_waits_for_full_average_window(self):
        signal = elephant_bar_signal(
            open_price=100.0,
            high=121.0,
            low=99.0,
            close=120.0,
            body_sizes=(1.0,) * 13 + (20.0,),
            num_bars=15,
            valid_close_percent=10.0,
            size_multiplier=1.8,
        )

        self.assertFalse(signal.buy)
        self.assertFalse(signal.sell)

    def test_entry_exit_prices_match_long_and_short_source_formulas(self):
        long_prices = entry_exit_prices(
            is_long=True,
            previous_high=112.0,
            previous_low=90.0,
            close=110.0,
            body_size=10.0,
            profit_multiplier=1.8,
        )
        short_prices = entry_exit_prices(
            is_long=False,
            previous_high=112.0,
            previous_low=90.0,
            close=100.0,
            body_size=10.0,
            profit_multiplier=1.8,
        )

        self.assertEqual(long_prices.stop_loss, 92.0)
        self.assertEqual(long_prices.take_profit, 128.0)
        self.assertEqual(short_prices.stop_loss, 110.0)
        self.assertEqual(short_prices.take_profit, 82.0)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = DynamicStopLossElephantBarConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            num_bars=strategy_data["num_bars"],
            valid_close_percent=strategy_data["valid_close_percent"],
            size_multiplier=strategy_data["size_multiplier"],
            profit_multiplier=strategy_data["profit_multiplier"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DynamicStopLossElephantBarConfig])
        self.assertEqual(len(strategies), 1)


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(StrategyCls, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            StrategyCls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = StrategyCls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(open_price, close):
    return SimpleNamespace(bar_type=BAR, open=SimpleNamespace(as_double=lambda: open_price),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, in_position=False, pending=False, signal=ElephantBarSignal(False, False)):
    calls = []
    state = {"positions": [object()] if in_position else [], "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(make_price=lambda value: value),
        config=SimpleNamespace(instrument_id=INSTRUMENT, profit_multiplier=1.8),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _previous_high=110.0, _previous_low=90.0, _exit_pending=False,
        _update_signal=lambda bar: signal,
        _has_pending_orders=lambda: state["pending"],
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(bracket=lambda **kw: kw),
        submit_order_list=lambda order_list: calls.append(("bracket", order_list["order_side"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_enter_with_protection"):
        setattr(stub, name, MethodType(getattr(StrategyCls, name), stub))
    return stub, calls, state


def test_bracket_entry_is_managed_sized_from_flat():
    stub, calls, _ = _stub(signal=ElephantBarSignal(True, False))
    StrategyCls.on_bar(stub, _bar(100.0, 105.0))
    assert calls == [("size", 105.0), ("bracket", OrderSide.BUY)]


def test_protected_position_is_held_and_not_added_to():
    stub, calls, _ = _stub(in_position=True, pending=True, signal=ElephantBarSignal(True, False))
    StrategyCls.on_bar(stub, _bar(100.0, 105.0))
    assert calls == []


def test_unprotected_position_closes_reduce_only_and_latches():
    stub, calls, state = _stub(in_position=True, signal=ElephantBarSignal(True, False))
    StrategyCls.on_bar(stub, _bar(100.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(positions=[], pending=True)
    StrategyCls.on_bar(stub, _bar(100.0, 105.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "bracket"]
    state["pending"] = False
    StrategyCls.on_bar(stub, _bar(100.0, 105.0))
    assert stub._exit_pending is False and calls[-1] == ("bracket", OrderSide.BUY)
