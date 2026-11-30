import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.dual_macd_quantitative_trading_strategy import (
    DualMacdQuantitativeTradingStrategy,
    DualMacdQuantitativeTradingStrategyConfig,
)
from strategies.dual_macd_quantitative_trading_strategy.strategy import dual_macd_signals


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualMacdQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            macd1_fast=10,
            macd1_slow=22,
            macd1_signal=9,
            macd2_fast=21,
            macd2_slow=45,
            macd2_signal=20,
            stoch_smooth_k=2,
            stoch_smooth_d=3,
            rsi_length=7,
            stoch_length=8,
            start_year=2018,
            stop_loss_pct=5.0,
            warmup_days=3,
            initial_capital=5000.0,
            order_fraction=0.8,
            max_total_exposure_fraction=0.96,
        )
        strategy = DualMacdQuantitativeTradingStrategy(config)
        self.assertEqual(strategy.config.macd2_slow, 45)

    def test_signal_direction_and_short_confirmation(self):
        self.assertEqual(
            dual_macd_signals(
                delta=1.0,
                delta2=0.5,
                uptrend=1.01,
                downtrend=1.01,
                stoch_rsi_d=0.0,
                year=2026,
                start_year=2018,
            ),
            (True, False),
        )
        self.assertEqual(
            dual_macd_signals(
                delta=-1.0,
                delta2=-0.5,
                uptrend=0.99,
                downtrend=0.99,
                stoch_rsi_d=20.01,
                year=2026,
                start_year=2018,
            ),
            (False, True),
        )
        self.assertEqual(
            dual_macd_signals(
                delta=-1.0,
                delta2=-0.5,
                uptrend=0.99,
                downtrend=0.99,
                stoch_rsi_d=20.0,
                year=2026,
                start_year=2018,
            ),
            (False, False),
        )

    def test_default_preset_loads_and_is_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy(
            "dual_macd_quantitative_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        self.assertLess(config.macd1_fast, config.macd1_slow)
        self.assertLess(config.macd2_fast, config.macd2_slow)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_synthetic_bars_initialize_all_indicators(self):
        config = DualMacdQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DualMacdQuantitativeTradingStrategy(config)
        for index in range(80):
            base = 100.0 + index * 0.1 + (index % 5) * 0.03
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{base:.2f}"),
                high=Price.from_str(f"{base + 0.50:.2f}"),
                low=Price.from_str(f"{base - 0.40:.2f}"),
                close=Price.from_str(f"{base + 0.10:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=1_700_000_000_000_000_000 + index,
                ts_init=1_700_000_000_000_000_000 + index,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._macd1.initialized)
        self.assertTrue(strategy._macd2.initialized)
        self.assertTrue(strategy._stoch_rsi.initialized)


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_macd_quantitative_trading_strategy import strategy as strategy_module
from strategies.dual_macd_quantitative_trading_strategy.strategy import DualMacdQuantitativeTradingStrategy, DualMacdQuantitativeTradingStrategyConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = DualMacdQuantitativeTradingStrategy._quantity(stub, 100.0)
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
    return DualMacdQuantitativeTradingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMacdQuantitativeTradingStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.8)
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

INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
NONE = (False, False)
LONG = (True, False)
SHORT = (False, True)


def _bar_stub(*, long=False, short=False, pending=False, signals=NONE, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_defer_flip'):
        setattr(stub, name, MethodType(getattr(DualMacdQuantitativeTradingStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualMacdQuantitativeTradingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualMacdQuantitativeTradingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT)
    DualMacdQuantitativeTradingStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualMacdQuantitativeTradingStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_long_stop_latches_and_closes_reduce_only():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(100.5, 95.01, 98.0))
    assert calls == []
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(100.5, 95.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(positions=[], long=False)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_while_orders_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(104.99, 99.0, 101.0))
    assert calls == []
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(105.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=LONG)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.97}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"macd1_fast": 30}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMacdQuantitativeTradingStrategy(_config(**overrides))


def test_stop_blocks_same_side_until_condition_clears():
    stub, calls, state = _bar_stub(long=True, signals=LONG, avg_px_open=100.0)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(100.5, 95.0, 98.0))
    assert stub._blocked_signal == 1
    state.update(positions=[], long=False)
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert not [c for c in calls if c[0] == "enter"]
    stub._advance = lambda bar, trade: NONE
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._blocked_signal == 0
    stub._advance = lambda bar, trade: LONG
    DualMacdQuantitativeTradingStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert calls[-1] == ("enter", OrderSide.BUY, 98.5)


if __name__ == "__main__":
    unittest.main()
