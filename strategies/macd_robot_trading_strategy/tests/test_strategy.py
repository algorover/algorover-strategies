from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_robot_trading_strategy as strategy_package
from strategies.macd_robot_trading_strategy.strategy import MacdRobotTradingStrategyConfig
from strategies.macd_robot_trading_strategy.strategy import macd_robot_action
from strategies.macd_robot_trading_strategy.strategy import stop_price


class SignalRulesTest(unittest.TestCase):
    def test_entry_crosses_above_fixed_line_only_when_flat(self) -> None:
        action = macd_robot_action(-0.001, -0.0004, -0.00045, -1.0, -0.5, -0.8, -0.4, "FLAT")
        self.assertEqual(action, "ENTER_LONG")
        action = macd_robot_action(-0.001, -0.0004, -0.00045, -1.0, -0.5, -0.8, -0.4, "LONG")
        self.assertIsNone(action)

    def test_exit_requires_upward_cross_and_positive_signal(self) -> None:
        action = macd_robot_action(0.1, 0.1, -0.00045, 0.1, 0.2, 0.4, 0.3, "LONG")
        self.assertEqual(action, "EXIT_LONG")
        action = macd_robot_action(0.1, 0.1, -0.00045, -0.4, -0.3, -0.1, -0.2, "LONG")
        self.assertIsNone(action)

    def test_stop_loss_uses_percent_units(self) -> None:
        self.assertAlmostEqual(stop_price(100.0, 0.05), 99.95)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdRobotTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ma_period=12,
            slow_ma_period=26,
            fast_length=12,
            slow_length=26,
            signal_length=9,
            simple_oscillator=False,
            simple_signal=False,
            enter_long_line=-0.00045,
            close_long_line=0.0001,
            stop_loss_percent=0.05,
            warmup_days=40,
        )
        self.assertEqual(
            (
                config.fast_ma_period,
                config.slow_ma_period,
                config.fast_length,
                config.slow_length,
                config.signal_length,
                config.enter_long_line,
                config.close_long_line,
                config.stop_loss_percent,
            ),
            (12, 26, 12, 26, 9, -0.00045, 0.0001, 0.05),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdRobotTradingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ma_period, config.slow_ma_period)
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_robot_trading_strategy", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdRobotTradingStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdRobotTradingStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdRobotTradingStrategy", "MacdRobotTradingStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-robot-trading-strategy")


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

from strategies.macd_robot_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdRobotTradingStrategy
CONFIG_CLS = strategy_module.MacdRobotTradingStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-robot-trading-strategy"
LEGACY_NOTIONAL = 0.015013
INVALID = [{"order_fraction": 0.02}, {"stop_loss_percent": 0.001}, {"stop_loss_percent": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_percent"]


def test_fixed_quantity_mapping_meets_venue_minimum_notional():
    cfg = _preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional == pytest.approx(75.065)
    assert notional >= 5.0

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


# --- Stop order / latch behaviour (stubbed engine) -----------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_ensure_stop", "_latch_exit", "_is_flat", "_has_pending", "_has_inflight_orders"]


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, ts_event=0,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: close + 0.5),
                           low=SimpleNamespace(as_double=lambda: close - 0.5),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, action=None, avg_px_open=100.0, open_positions=None, open_orders=(),
          inflight=()):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=3.0)] if long else []
    state = {"positions": positions if open_positions is None else open_positions, "long": long,
             "orders": list(open_orders), "inflight": list(inflight)}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda p: round(p, 4)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_percent=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: state["inflight"]),
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("stop_market", kw["order_side"], kw["quantity"],
                                      kw["trigger_price"], kw["reduce_only"])),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: action,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


RESTING_STOP = SimpleNamespace(is_reduce_only=True, side=OrderSide.SELL)


def test_flat_entry_signal_enters_long():
    stub, calls, _ = _stub(action="ENTER_LONG")
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_signal_exit_cancels_stop_and_closes_reduce_only_with_latch():
    stub, calls, _ = _stub(long=True, action="EXIT_LONG", open_orders=[RESTING_STOP])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_resting_stop_is_kept_and_long_never_adds():
    stub, calls, _ = _stub(long=True, action="ENTER_LONG", open_orders=[RESTING_STOP])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == []


def test_restart_rebuilds_missing_stop_from_actual_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("submit", ("stop_market", OrderSide.SELL, 3.0, 98.0, True))]
    assert stub._exit_pending is False


def test_restart_breached_or_unrecorded_position_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(98.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert ("close", INSTRUMENT, True) in calls
    stub, calls, _ = _stub(long=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(101.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(action="ENTER_LONG", open_orders=[RESTING_STOP])
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and ("cancel", INSTRUMENT) in calls
    assert not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(action="ENTER_LONG", inflight=[object()])
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == []
