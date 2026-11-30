from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.macd_rsi_combined_long_term_trading_strategy import MacdRsiCombinedLongTermStrategy
from strategies.macd_rsi_combined_long_term_trading_strategy import MacdRsiCombinedLongTermStrategyConfig
from strategies.macd_rsi_combined_long_term_trading_strategy.strategy import bars_since
from strategies.macd_rsi_combined_long_term_trading_strategy.strategy import protective_prices
from strategies.macd_rsi_combined_long_term_trading_strategy.strategy import signal_direction


class SourceDefaultTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = MacdRsiCombinedLongTermStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertTrue(config.enable_long)
        self.assertTrue(config.enable_short)
        self.assertEqual(config.long_stop_loss_pct, 50.0)
        self.assertEqual(config.long_take_profit_pct, 50.0)
        self.assertEqual(config.short_stop_loss_pct, 50.0)
        self.assertEqual(config.short_take_profit_pct, 50.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.macd_fast_length, 12)
        self.assertEqual(config.macd_slow_length, 26)
        self.assertEqual(config.macd_signal_length, 9)


class SignalTest(unittest.TestCase):
    def test_recent_oversold_macd_cross_returns_buy(self) -> None:
        side = signal_direction(-2.0, -1.0, 0.5, 0.0, 10, None, True, True)
        self.assertEqual(side, OrderSide.BUY)

    def test_recent_overbought_macd_cross_returns_sell(self) -> None:
        side = signal_direction(2.0, 1.0, -0.5, 0.0, None, 10, True, True)
        self.assertEqual(side, OrderSide.SELL)

    def test_signal_expires_after_ten_complete_bars(self) -> None:
        side = signal_direction(-2.0, -1.0, 0.5, 0.0, 11, None, True, True)
        self.assertIsNone(side)

    def test_disabled_direction_is_not_returned(self) -> None:
        side = signal_direction(-2.0, -1.0, 0.5, 0.0, 0, None, False, True)
        self.assertIsNone(side)

    def test_bars_since_matches_current_bar_and_missing_history(self) -> None:
        self.assertEqual(bars_since(None, True), 0)
        self.assertEqual(bars_since(9, False), 10)
        self.assertIsNone(bars_since(None, False))


class ProtectivePricesTest(unittest.TestCase):
    def test_long_levels_use_long_percentages(self) -> None:
        self.assertEqual(protective_prices(100.0, OrderSide.BUY, 50.0, 50.0), (150.0, 50.0))

    def test_short_levels_use_short_percentages(self) -> None:
        self.assertEqual(protective_prices(100.0, OrderSide.SELL, 50.0, 50.0), (50.0, 150.0))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(MacdRsiCombinedLongTermStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdRsiCombinedLongTermStrategy, Strategy))

    def test_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "macd_rsi_combined_long_term_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, MacdRsiCombinedLongTermStrategy)
        self.assertIs(resolved.config_cls, MacdRsiCombinedLongTermStrategyConfig)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MacdRsiCombinedLongTermStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)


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

from strategies.macd_rsi_combined_long_term_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdRsiCombinedLongTermStrategy
CONFIG_CLS = strategy_module.MacdRsiCombinedLongTermStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-rsi-combined-long-term-trading-strategy"
LEGACY_NOTIONAL = 10.0 * 0.000061133
INVALID = [{"order_fraction": 0.001}, {"long_stop_loss_pct": 0.0}, {"short_stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"long_take_profit_pct": -1.0}]
STOP_PARAMS = ["long_stop_loss_pct", "short_stop_loss_pct"]


def test_fixed_quantity_mapping_meets_venue_minimum_notional():
    cfg = _preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional == pytest.approx(61.133)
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


# --- Bracket stop / latch behaviour (stubbed engine) ---------------------------------
from nautilus_trader.model.enums import OrderType  # noqa: E402

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_ensure_stop", "_latch_exit", "_is_flat", "_has_pending"]
RESTING_STOP = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
RESTING_TP = SimpleNamespace(is_reduce_only=True, order_type=OrderType.LIMIT)


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, ts_event=0,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: close + 0.5),
                           low=SimpleNamespace(as_double=lambda: close - 0.5),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, side=None, avg_px_open=100.0, open_positions=None,
          open_orders=(), inflight=()):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=3.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "orders": list(open_orders), "inflight": list(inflight)}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda p: round(p, 4)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR,
                               long_stop_loss_pct=50.0, short_stop_loss_pct=40.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: state["inflight"]),
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("stop_market", kw["order_side"], kw["quantity"],
                                      kw["trigger_price"], kw["reduce_only"])),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: side,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_submits_bracket_entry():
    stub, calls, _ = _stub(side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_opposite_signal_closes_with_latch_and_never_reverses_same_bar():
    stub, calls, _ = _stub(long=True, side=OrderSide.SELL, open_orders=[RESTING_STOP, RESTING_TP])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_resting_bracket_stop_is_kept_and_same_side_never_adds():
    stub, calls, _ = _stub(long=True, side=OrderSide.BUY, open_orders=[RESTING_TP, RESTING_STOP])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == []


def test_restart_rebuilds_missing_stop_from_actual_average_entry():
    stub, calls, _ = _stub(long=True, open_orders=[RESTING_TP])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("submit", ("stop_market", OrderSide.SELL, 3.0, 50.0, True))]
    stub, calls, _ = _stub(short=True)
    Strategy.on_bar(stub, _market_bar(101.0))
    assert calls == [("submit", ("stop_market", OrderSide.BUY, 3.0, 140.0, True))]


def test_restart_breached_or_unrecorded_position_is_closed_via_latch():
    stub, calls, _ = _stub(long=True)
    Strategy.on_bar(stub, _market_bar(50.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True)
    Strategy.on_bar(stub, _market_bar(140.0))
    assert ("close", INSTRUMENT, True) in calls
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0))
    assert ("close", INSTRUMENT, True) in calls
    stub, calls, _ = _stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(101.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=OrderSide.BUY, open_orders=[RESTING_TP])
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and ("cancel", INSTRUMENT) in calls
    assert not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(side=OrderSide.BUY, inflight=[object()])
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == []
