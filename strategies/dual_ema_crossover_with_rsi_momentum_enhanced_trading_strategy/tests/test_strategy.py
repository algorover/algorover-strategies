import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy import (
    DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy,
)
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy import (
    DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig,
)
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy.strategy import (
    bracket_exit_reason,
)
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy.strategy import (
    exit_levels,
)
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy.strategy import (
    source_signals,
)
from strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy import (
    strategy as strategy_module,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
STRATEGY_CLS = DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy
CONFIG_CLS = DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig
SIZING = "_qty"


class DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy",
                "DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig",
            ],
        )
        self.assertTrue(
            issubclass(
                DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig,
                StrategyConfig,
            ),
        )
        self.assertTrue(
            issubclass(DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy, Strategy),
        )
        descriptor = resolve_strategy(
            "dual_ema_crossover_with_rsi_momentum_enhanced_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig,
        )

    def test_explicit_source_defaults_construct(self) -> None:
        config = DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_short=9,
            ema_long=21,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            stop_loss_percent=1.0,
            take_profit_percent=2.0,
            warmup_days=42,
            initial_capital=10000.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.12,
        )
        self.assertIsInstance(
            DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy(config),
            Strategy,
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads(
            (package_path / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig(
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_short, config.ema_long)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days, config.ema_long)

    def test_signal_direction_and_strict_rsi_filters_match_source(self) -> None:
        self.assertEqual(
            source_signals(
                previous_fast_ema=99.0,
                previous_slow_ema=100.0,
                fast_ema=101.0,
                slow_ema=100.0,
                rsi=69.999,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
            ),
            (True, False),
        )
        self.assertEqual(
            source_signals(
                previous_fast_ema=101.0,
                previous_slow_ema=100.0,
                fast_ema=99.0,
                slow_ema=100.0,
                rsi=30.001,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
            ),
            (False, True),
        )
        self.assertEqual(
            source_signals(
                previous_fast_ema=99.0,
                previous_slow_ema=100.0,
                fast_ema=101.0,
                slow_ema=100.0,
                rsi=70.0,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
            ),
            (False, False),
        )

    def test_fixed_stop_and_take_profit_match_source(self) -> None:
        self.assertEqual(
            exit_levels(
                side=OrderSide.BUY,
                close=100.0,
                stop_loss_percent=1.0,
                take_profit_percent=2.0,
            ),
            (99.0, 102.0),
        )
        self.assertEqual(
            exit_levels(
                side=OrderSide.SELL,
                close=100.0,
                stop_loss_percent=1.0,
                take_profit_percent=2.0,
            ),
            (101.0, 98.0),
        )

    def test_bracket_exit_follows_inferred_intrabar_path(self) -> None:
        self.assertEqual(
            bracket_exit_reason(
                side=OrderSide.BUY,
                bar_open=100.8,
                bar_high=102.5,
                bar_low=98.5,
                stop_price=99.0,
                take_profit_price=102.0,
            ),
            "TAKE_PROFIT_EXIT",
        )
        self.assertEqual(
            bracket_exit_reason(
                side=OrderSide.SELL,
                bar_open=99.2,
                bar_high=101.5,
                bar_low=97.5,
                stop_price=101.0,
                take_profit_price=98.0,
            ),
            "TAKE_PROFIT_EXIT",
        )

    def test_marketplace_version_is_semver(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads(
            (package_path / "marketplace.json").read_text(encoding="utf-8"),
        )
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              bracket=(90.0, 120.0)):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "long": long, "short": short}

    class _Value:
        def __init__(self, value):
            self.value = value

        def update(self, _):
            return self.value

    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, rsi_overbought=70.0,
                               rsi_oversold=30.0, stop_loss_percent=1.0, take_profit_percent=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        fast_ema=_Value(11.0), slow_ema=_Value(10.0), rsi=_Value(50.0),
        active_stop=bracket[0] if (long or short) and bracket else None,
        active_take_profit=bracket[1] if (long or short) and bracket else None,
        _pending_brackets={}, _exit_pending=False, _deferred_entry=None,
        _update_indicators=lambda bar: None,
        _indicators_ready=lambda: True,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, bracket: calls.append(("enter", side, price, bracket)),
    )
    for name in ("_active_exit_reason", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _signals(monkeypatch, value):
    monkeypatch.setattr(strategy_module, "source_signals", lambda **kw: value)


def test_flat_signal_enters_with_signal_close_bracket(monkeypatch):
    _signals(monkeypatch, (True, False))
    stub, calls, _ = _bar_stub()
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, (99.0, 102.0))]


def test_reversal_closes_first_and_opens_only_after_position_closed(monkeypatch):
    _signals(monkeypatch, (True, False))
    stub, calls, state = _bar_stub(short=True, bracket=(110.0, 80.0))
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, (99.0, 102.0))
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, (99.0, 102.0))
    assert stub._deferred_entry is None and stub.active_stop is None


def test_reversal_not_opened_while_opposite_side_open_or_pending(monkeypatch):
    _signals(monkeypatch, (False, True))
    stub, calls, _ = _bar_stub(long=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True)
    STRATEGY_CLS.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_signal_is_ignored(monkeypatch):
    _signals(monkeypatch, (True, False))
    stub, calls, _ = _bar_stub(long=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert calls == []


def test_bracket_stop_cancels_and_closes_reduce_only_and_latches(monkeypatch):
    _signals(monkeypatch, (False, True))
    stub, calls, _ = _bar_stub(long=True, bracket=(99.0, 102.0))
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 100.5, 98.9, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_position_without_bracket_is_closed(monkeypatch):
    _signals(monkeypatch, (False, False))
    stub, calls, _ = _bar_stub(long=True, bracket=None)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(monkeypatch):
    _signals(monkeypatch, (True, False))
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0:2] == ("enter", OrderSide.BUY)


def test_entry_fill_activates_bracket():
    stub = SimpleNamespace(_pending_brackets={"O-1": (99.0, 102.0)}, active_stop=None,
                           active_take_profit=None)
    STRATEGY_CLS.on_order_filled(stub, SimpleNamespace(client_order_id="O-1"))
    assert (stub.active_stop, stub.active_take_profit) == (99.0, 102.0)
    STRATEGY_CLS.on_order_filled(stub, SimpleNamespace(client_order_id="O-2"))
    assert (stub.active_stop, stub.active_take_profit) == (99.0, 102.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
