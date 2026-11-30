from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from strategies.gooners_btc_weekly_rsi_hack_strategy import GoonersBtcWeeklyRsiHackStrategy
from strategies.gooners_btc_weekly_rsi_hack_strategy import GoonersBtcWeeklyRsiHackStrategyConfig
from strategies.gooners_btc_weekly_rsi_hack_strategy.strategy import _WilderRsi
from strategies.gooners_btc_weekly_rsi_hack_strategy.strategy import crossing_action


class CrossingActionTest(unittest.TestCase):
    def test_enters_long_only_on_strict_upward_crossing(self) -> None:
        self.assertEqual(crossing_action(52.0, 52.1, 52.0, 52.0), OrderSide.BUY)
        self.assertIsNone(crossing_action(52.1, 53.0, 52.0, 52.0))
        self.assertIsNone(crossing_action(51.0, 52.0, 52.0, 52.0))

    def test_closes_long_only_on_strict_downward_crossing(self) -> None:
        self.assertEqual(crossing_action(52.0, 51.9, 52.0, 52.0), OrderSide.SELL)
        self.assertIsNone(crossing_action(51.9, 51.0, 52.0, 52.0))
        self.assertIsNone(crossing_action(53.0, 52.0, 52.0, 52.0))

    def test_ignores_crossing_until_both_rsi_values_exist(self) -> None:
        self.assertIsNone(crossing_action(None, 53.0, 52.0, 52.0))
        self.assertIsNone(crossing_action(51.0, None, 52.0, 52.0))


class WilderRsiTest(unittest.TestCase):
    def test_seeds_from_period_changes_then_uses_wilder_smoothing(self) -> None:
        indicator = _WilderRsi(3)
        for value in (10.0, 11.0, 10.0):
            indicator.update_raw(value)
        self.assertFalse(indicator.initialized)
        indicator.update_raw(12.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 75.0)
        indicator.update_raw(11.0)
        self.assertAlmostEqual(indicator.value or 0.0, 54.54545454545455)

    def test_flat_seed_remains_undefined_like_pinescript(self) -> None:
        indicator = _WilderRsi(2)
        for value in (10.0, 10.0, 10.0):
            indicator.update_raw(value)
        self.assertTrue(indicator.initialized)
        self.assertIsNone(indicator.value)


class PositionLifecycleTest(unittest.TestCase):
    def test_sell_cross_only_closes_an_existing_long(self) -> None:
        cancel_all_orders = Mock()
        close_all_positions = Mock()
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id="TEST.PERP"),
            portfolio=SimpleNamespace(is_net_long=Mock(return_value=True)),
            cancel_all_orders=cancel_all_orders,
            close_all_positions=close_all_positions,
        )

        GoonersBtcWeeklyRsiHackStrategy._close_long(strategy)

        cancel_all_orders.assert_called_once_with("TEST.PERP")
        close_all_positions.assert_called_once_with("TEST.PERP", reduce_only=True)

    def test_sell_cross_does_not_open_a_short(self) -> None:
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id="TEST.PERP"),
            portfolio=SimpleNamespace(is_net_long=Mock(return_value=False)),
            cancel_all_orders=Mock(),
            close_all_positions=Mock(),
        )

        GoonersBtcWeeklyRsiHackStrategy._close_long(strategy)

        strategy.cancel_all_orders.assert_not_called()
        strategy.close_all_positions.assert_not_called()


class PackageExportsTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(GoonersBtcWeeklyRsiHackStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(GoonersBtcWeeklyRsiHackStrategy, Strategy))

    def test_package_all_exposes_only_the_concrete_pair(self) -> None:
        from strategies import gooners_btc_weekly_rsi_hack_strategy

        self.assertEqual(
            set(gooners_btc_weekly_rsi_hack_strategy.__all__),
            {
                "GoonersBtcWeeklyRsiHackStrategy",
                "GoonersBtcWeeklyRsiHackStrategyConfig",
            },
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.gooners_btc_weekly_rsi_hack_strategy import strategy as _v3_module

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_CLASS = _v3_module.GoonersBtcWeeklyRsiHackStrategy
_V3_CONFIG = _v3_module.GoonersBtcWeeklyRsiHackStrategyConfig


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _v3_event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _v3_pytest.approx(expected, abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())["slug"]


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3_CONFIG(**cfg)


@_v3_pytest.mark.parametrize("overrides", [{"order_fraction": 0.0001}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3_CLASS(_v3_config())
    manifest = _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(1 * 61.133 / 1000000)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


_V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
_V3_BAR = _V3BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _v3_bar_stub(*, long=False, pending=False, previous_rsi=None, rsi=None, avg_px_open=100.0,
                 open_positions=None):
    calls = []
    positions = [_V3NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _V3NS(
        id="S-1", instrument=object(), previous_rsi=previous_rsi, rsi=_V3NS(value=rsi),
        config=_V3NS(instrument_id=_V3_INSTRUMENT, bar_type=_V3_BAR, stop_loss_pct=10.0,
                     buy_level=48.0, sell_level=48.0),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_rsi=lambda bar: None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
        _close_long=lambda: calls.append(("signal_close",)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _V3MethodType(getattr(_V3_CLASS, name), stub))
    return stub, calls, state


def _v3_market_bar(high, low, close):
    return _V3NS(bar_type=_V3_BAR, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close))


def test_v3_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _v3_bar_stub(long=True, previous_rsi=40.0, rsi=60.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_stop_boundary_and_restart_rebuild_from_average_entry():
    stub, calls, _ = _v3_bar_stub(long=True, avg_px_open=200.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 180.01, 190.0))
    assert calls == []
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 180.0, 190.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_bar_stub(long=True, open_positions=[])
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _v3_bar_stub(pending=True, previous_rsi=40.0, rsi=60.0)
    stub._exit_pending = True
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_entry_is_sized_through_managed_decision(capsys):
    stub = _v3_sizing_stub()
    submitted = []
    stub.portfolio = _V3NS(is_net_long=lambda i: False, is_net_short=lambda i: False)
    stub.id = "S-1"
    stub.cache = _V3NS(orders_open=lambda **kw: [], orders_inflight=lambda **kw: [])
    stub._has_pending_orders = lambda: False
    stub._qty = lambda price: _V3_CLASS._qty(stub, price)
    stub.order_factory = _V3NS(market=lambda **kw: kw)
    stub.submit_order = submitted.append
    snapshot = _V3NS(current_equity=1000000.0, current_gross_exposure=0.0,
                     reserved_open_order_exposure=0.0)
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot):
        _V3_CLASS._enter_long(stub, 50.0)
    cfg = stub.config
    expected = cfg.initial_capital * cfg.leverage * cfg.order_fraction / (50.0 * 2.0)
    assert float(submitted[0]["quantity"]) == _v3_pytest.approx(expected, abs=0.01)


if __name__ == "__main__":
    unittest.main()
