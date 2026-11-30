import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_wavetrend_fibonacci import (
    DynamicWaveTrendFibonacci,
    DynamicWaveTrendFibonacciConfig,
)
from strategies.dynamic_wavetrend_fibonacci import strategy as strategy_module
from strategies.dynamic_wavetrend_fibonacci.strategy import (
    WilderRsi,
    bracket_prices,
    entry_signals,
    fibonacci_levels,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicWaveTrendFibonacciTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicWaveTrendFibonacciConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            channel_length=10,
            average_length=21,
            wave_trend_sma_length=4,
            over_bought_level_1=60.0,
            over_bought_level_2=53.0,
            over_sold_level_1=-60.0,
            over_sold_level_2=-53.0,
            rsi_length=14,
            pip_ticks=10.0,
            long_take_profit_pips=300.0,
            long_stop_loss_pips=700.0,
            short_take_profit_pips=3500.0,
            short_stop_loss_pips=7000.0,
        )

        strategy = DynamicWaveTrendFibonacci(config)

        self.assertEqual(strategy.config.channel_length, 10)
        self.assertEqual(strategy.config.short_stop_loss_pips, 7000.0)

    def test_wilder_rsi_seeds_and_smooths(self):
        rsi = WilderRsi(period=3)

        values = [rsi.update(close) for close in [10.0, 11.0, 10.0, 12.0, 11.0]]

        self.assertIsNone(values[2])
        self.assertAlmostEqual(values[3], 75.0)
        self.assertAlmostEqual(values[4], 54.54545454545455)

    def test_signal_direction_matches_source(self):
        levels = fibonacci_levels(80.0, 120.0)

        buy, sell = entry_signals(
            rsi=29.0,
            close=90.0,
            fib_levels=levels,
            cross_up=True,
            cross_down=False,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

        buy, sell = entry_signals(
            rsi=71.0,
            close=110.0,
            fib_levels=levels,
            cross_up=False,
            cross_down=True,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

    def test_source_exit_distances_preserve_long_short_asymmetry(self):
        long_take_profit, long_stop = bracket_prices(
            close=50000.0,
            pip_value=1.0,
            take_profit_pips=300.0,
            stop_loss_pips=700.0,
            is_long=True,
        )
        short_take_profit, short_stop = bracket_prices(
            close=50000.0,
            pip_value=1.0,
            take_profit_pips=3500.0,
            stop_loss_pips=7000.0,
            is_long=False,
        )

        self.assertEqual((long_take_profit, long_stop), (50300.0, 49300.0))
        self.assertEqual((short_take_profit, short_stop), (46500.0, 57000.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])

        config = DynamicWaveTrendFibonacciConfig(**strategy_values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_discovery_resolves_exact_package_classes(self):
        descriptor = resolve_strategy(
            "dynamic_wavetrend_fibonacci", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, DynamicWaveTrendFibonacciConfig)
        self.assertIs(descriptor.strategy_cls, DynamicWaveTrendFibonacci)


# --- Strategy Refactor V3 contract -------------------------------------------------

INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SLUG = "dynamic-wavetrend-fibonacci"


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())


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
        result = DynamicWaveTrendFibonacci._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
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
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _exit_side=None,
        _take_profit_price=None, _stop_loss_price=None,
        _has_pending_order=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_loss_hit", "_latch_exit", "_has_position", "_exit_was_touched",
                 "_clear_exit", "_open"):
        setattr(stub, name, MethodType(getattr(DynamicWaveTrendFibonacci, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_percent_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    assert DynamicWaveTrendFibonacci._stop_loss_hit(stub, high=101.0, low=90.01) is False
    DynamicWaveTrendFibonacci._advance(stub, bar=_market_bar(101.0, 90.0, 95.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_percent_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    assert DynamicWaveTrendFibonacci._stop_loss_hit(stub, high=109.99, low=99.0) is False
    DynamicWaveTrendFibonacci._advance(stub, bar=_market_bar(110.0, 99.0, 105.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_tick_exit_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    stub._exit_side, stub._take_profit_price, stub._stop_loss_price = OrderSide.BUY, 103.0, 99.3
    DynamicWaveTrendFibonacci._advance(stub, bar=_market_bar(101.0, 99.2, 100.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_loss_price is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DynamicWaveTrendFibonacci._advance(stub, bar=_market_bar(101.0, 99.0, 100.0), trade=True)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    DynamicWaveTrendFibonacci._advance(stub, bar=_market_bar(101.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is True
    assert not [c for c in calls if c[0] in ("enter", "close")]
    state["pending"] = False
    assert DynamicWaveTrendFibonacci._latch_exit(stub, False) is False
    assert stub._exit_pending is False


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True)
    stub._has_pending_order = lambda: state["pending"]
    DynamicWaveTrendFibonacci._open(stub, OrderSide.BUY, 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    # Still short: the deferred entry must not open.
    DynamicWaveTrendFibonacci.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["short"] = False
    state["pending"] = True
    DynamicWaveTrendFibonacci.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["pending"] = False
    DynamicWaveTrendFibonacci.on_position_closed(stub, event)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_flat_open_enters_directly():
    stub, calls, _ = _bar_stub()
    DynamicWaveTrendFibonacci._open(stub, OrderSide.SELL, 99.0)
    assert calls == [("enter", OrderSide.SELL, 99.0)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicWaveTrendFibonacciConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.04},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"long_stop_loss_pips": 0.5},
    {"short_stop_loss_pips": 0.5},
    {"rsi_oversold": 80.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicWaveTrendFibonacci(_config(**overrides))


def test_preset_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicWaveTrendFibonacci(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "long_stop_loss_pips", "short_stop_loss_pips"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
