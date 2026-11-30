from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_crossover_dual_tp_sl as strategy_package
from strategies.ema_crossover_dual_tp_sl import EmaCrossoverDualTpSlStrategy
from strategies.ema_crossover_dual_tp_sl import EmaCrossoverDualTpSlStrategyConfig
from strategies.ema_crossover_dual_tp_sl.strategy import protective_prices
from strategies.ema_crossover_dual_tp_sl.strategy import signal_direction


class SignalDirectionTest(unittest.TestCase):
    def test_returns_buy_only_for_upward_crossover(self) -> None:
        self.assertEqual(signal_direction(99.0, 100.0, 101.0, 100.0), OrderSide.BUY)
        self.assertIsNone(signal_direction(101.0, 100.0, 102.0, 101.0))

    def test_returns_sell_only_for_downward_crossover(self) -> None:
        self.assertEqual(signal_direction(101.0, 100.0, 99.0, 100.0), OrderSide.SELL)
        self.assertIsNone(signal_direction(99.0, 100.0, 98.0, 99.0))


class ProtectivePricesTest(unittest.TestCase):
    def test_long_uses_close_for_profit_and_long_ema_for_stop(self) -> None:
        self.assertEqual(
            protective_prices(100.0, 98.0, OrderSide.BUY, 200, 100, 0.1),
            (120.0, 88.0),
        )

    def test_short_uses_close_for_profit_and_long_ema_for_stop(self) -> None:
        self.assertEqual(
            protective_prices(100.0, 102.0, OrderSide.SELL, 200, 100, 0.1),
            (80.0, 112.0),
        )


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            item
            for item in exported
            if inspect.isclass(item)
            and issubclass(item, StrategyConfig)
            and item is not StrategyConfig
        ]
        strategies = [
            item
            for item in exported
            if inspect.isclass(item) and issubclass(item, Strategy) and item is not Strategy
        ]
        self.assertEqual(configs, [EmaCrossoverDualTpSlStrategyConfig])
        self.assertEqual(strategies, [EmaCrossoverDualTpSlStrategy])

    def test_recommended_preset_and_marketplace_version(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        config = json.loads((package_root / "configs" / "default.json").read_text())
        marketplace = json.loads((package_root / "marketplace.json").read_text())
        self.assertEqual(
            config["strategy"]["instrument_id"],
            config["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            config["strategy"]["bar_type"],
            config["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(config["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_dual_tp_sl import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverDualTpSlStrategy
V3_CONFIG = strategy_module.EmaCrossoverDualTpSlStrategyConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-dual-tp-sl"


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


def _config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderType


def _stub(*, long=False, short=False, pending_orders=(), positions=None, side=None):
    calls = []
    has_pos = long or short
    state = {"positions": ([SimpleNamespace(avg_px_open=100.0)] if has_pos else [])
             if positions is None else positions,
             "orders": list(pending_orders)}
    stub = SimpleNamespace(
        id="S-1",
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="BAR", tp_pips=300, sl_pips=150),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: []),
        short_ema=SimpleNamespace(initialized=True, value=2.0),
        long_ema=SimpleNamespace(initialized=True, value=1.0),
        _update_indicators=lambda bar: None,
        _pending_reversal=None, _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda *args: calls.append(("enter",) + args),
    )
    for name in ("_has_position", "_position_is_opposite", "_is_protected", "_latch_exit",
                 "_has_pending_orders"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


STOP = SimpleNamespace(order_type=OrderType.STOP_MARKET)
LIMIT = SimpleNamespace(order_type=OrderType.LIMIT)


def _bar(close=100.0):
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close))


def _run(stub, side):
    with patch.object(strategy_module, "signal_direction", return_value=side):
        V3_CLASS.on_bar(stub, _bar())


def test_reversal_cancels_bracket_closes_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True, pending_orders=[STOP, LIMIT])
    _run(stub, OrderSide.BUY)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_reversal[0] == OrderSide.BUY
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # portfolio still short
    stub2, calls2, state2 = _stub(short=True, pending_orders=[STOP, LIMIT])
    _run(stub2, OrderSide.BUY)
    stub2.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    state2["orders"] = []
    V3_CLASS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls2[-1][0] == "enter" and calls2[-1][1] == OrderSide.BUY


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _stub(short=True, pending_orders=[STOP, LIMIT])
    _run(stub, OrderSide.BUY)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_protected_position_ignores_same_side_signal():
    stub, calls, _ = _stub(long=True, pending_orders=[STOP, LIMIT])
    _run(stub, OrderSide.BUY)
    assert calls == []


def test_restart_position_without_live_stop_is_closed_through_latch():
    stub, calls, state = _stub(long=True, pending_orders=[LIMIT])
    _run(stub, None)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Latch keeps blocking entries until flat with nothing pending.
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    _run(stub, OrderSide.BUY)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    _run(stub, OrderSide.BUY)
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, pending_orders=[STOP], positions=[])
    _run(stub, None)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"ema_short_length": 50},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
