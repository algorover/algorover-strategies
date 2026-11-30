from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from strategies.hilo_activator_macd_dynamic_sl_tp import HiloActivatorMacdDynamicSlTpStrategy
from strategies.hilo_activator_macd_dynamic_sl_tp import HiloActivatorMacdDynamicSlTpStrategyConfig
from strategies.hilo_activator_macd_dynamic_sl_tp.strategy import _HiloActivator
from strategies.hilo_activator_macd_dynamic_sl_tp.strategy import _WilderAtr
from strategies.hilo_activator_macd_dynamic_sl_tp.strategy import protective_prices
from strategies.hilo_activator_macd_dynamic_sl_tp.strategy import signal_direction


class SignalDirectionTest(unittest.TestCase):
    def test_returns_buy_for_macd_cross_in_green_state(self) -> None:
        self.assertEqual(
            signal_direction(-1.0, 0.0, 1.0, 0.0, 99.0, 100.0),
            OrderSide.BUY,
        )

    def test_returns_sell_for_macd_cross_in_red_state(self) -> None:
        self.assertEqual(
            signal_direction(1.0, 0.0, -1.0, 0.0, 101.0, 100.0),
            OrderSide.SELL,
        )

    def test_rejects_cross_when_hilo_state_has_the_opposite_color(self) -> None:
        self.assertIsNone(signal_direction(-1.0, 0.0, 1.0, 0.0, 101.0, 100.0))


class ProtectivePricesTest(unittest.TestCase):
    def test_returns_long_atr_levels(self) -> None:
        self.assertEqual(
            protective_prices(100.0, 5.0, OrderSide.BUY, 1.0, 2.0),
            (110.0, 95.0),
        )

    def test_returns_short_atr_levels(self) -> None:
        self.assertEqual(
            protective_prices(100.0, 5.0, OrderSide.SELL, 1.0, 2.0),
            (90.0, 105.0),
        )


class WilderAtrTest(unittest.TestCase):
    def test_seeds_then_uses_wilder_smoothing(self) -> None:
        indicator = _WilderAtr(3)
        indicator.update_raw(11.0, 9.0, 10.0)
        indicator.update_raw(13.0, 10.0, 12.0)
        indicator.update_raw(14.0, 11.0, 13.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 8.0 / 3.0)
        indicator.update_raw(17.0, 12.0, 16.0)
        self.assertAlmostEqual(indicator.value, 31.0 / 9.0)


class HiloActivatorTest(unittest.TestCase):
    def test_uses_period_as_zero_based_valuewhen_occurrence(self) -> None:
        indicator = _HiloActivator(1)
        indicator.update_raw(10.0, 8.0, 9.0)
        indicator.update_raw(11.0, 9.0, 9.5)
        indicator.update_raw(12.0, 10.0, 11.5)
        self.assertIsNone(indicator.value)
        indicator.update_raw(13.0, 11.0, 11.0)
        indicator.update_raw(14.0, 12.0, 13.5)
        self.assertEqual(indicator.value, 12.0)


class PackageExportsTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(HiloActivatorMacdDynamicSlTpStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(HiloActivatorMacdDynamicSlTpStrategy, Strategy))


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.hilo_activator_macd_dynamic_sl_tp import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.HiloActivatorMacdDynamicSlTpStrategy
CONFIG_CLS = strategy_module.HiloActivatorMacdDynamicSlTpStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "hilo-activator-macd-dynamic-sl-tp"
LEGACY_NOTIONAL = 0.00075
INVALID = [{"order_fraction": 0.001}, {"stop_loss_atr": 0.05}, {"macd_fast_length": 26},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_atr"]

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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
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
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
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






# --- Bracket protection / exit-latch behaviour (stubbed engine) -----------------------
from nautilus_trader.model.enums import OrderType  # noqa: E402

INSTRUMENT = "TEST-PERP.BINANCE"


def _stub(*, side=0, orders=(), inflight=(), signal_side=None):
    calls = []
    state = {"long": side == 1, "short": side == -1, "orders": list(orders)}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="B"),
        macd=SimpleNamespace(line=0.0, signal=0.0, initialized=True),
        atr=SimpleNamespace(initialized=True, value=1.0), hilo=SimpleNamespace(value=None),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: list(inflight)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _update_indicators=lambda bar: None,
        _submit_entry=lambda s, close: calls.append(("enter", s, close)),
    )
    for name in ("_latch_exit", "_has_protective_stop", "_has_position", "_position_is_opposite",
                 "_has_pending_orders"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(close=100.0):
    return SimpleNamespace(bar_type="B", close=SimpleNamespace(as_double=lambda: close))


def _run(stub, side):
    with patch.object(strategy_module, "signal_direction", return_value=side):
        Strategy.on_bar(stub, _bar())


def test_bracket_entry_only_when_flat_without_orders():
    stub, calls, _ = _stub()
    _run(stub, OrderSide.BUY)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _stub(orders=[SimpleNamespace(order_type=OrderType.MARKET)])
    _run(stub, OrderSide.BUY)
    assert not calls


def test_protected_position_is_left_to_resting_bracket():
    stop = SimpleNamespace(order_type=OrderType.STOP_MARKET)
    stub, calls, _ = _stub(side=1, orders=[stop])
    _run(stub, OrderSide.BUY)
    assert not calls
    stub, calls, _ = _stub(side=1, inflight=[stop])
    _run(stub, None)
    assert not calls


def test_restart_position_without_working_stop_closes_via_latch():
    tp_only = SimpleNamespace(order_type=OrderType.LIMIT)
    stub, calls, _ = _stub(side=-1, orders=[tp_only])
    _run(stub, OrderSide.SELL)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_opposite_signal_closes_without_opening():
    stop = SimpleNamespace(order_type=OrderType.STOP_MARKET)
    stub, calls, _ = _stub(side=1, orders=[stop])
    _run(stub, OrderSide.SELL)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(orders=[SimpleNamespace(order_type=OrderType.MARKET)])
    stub._exit_pending = True
    _run(stub, OrderSide.BUY)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    _run(stub, OrderSide.BUY)
    assert stub._exit_pending is False


if __name__ == "__main__":
    unittest.main()
