import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.optimized_macd_atr_trend import OptimizedMacdAtrTrend
from strategies.optimized_macd_atr_trend import OptimizedMacdAtrTrendConfig
from strategies.optimized_macd_atr_trend import strategy as strategy_module
from strategies.optimized_macd_atr_trend.strategy import _WilderAtr
from strategies.optimized_macd_atr_trend.strategy import bracket_prices
from strategies.optimized_macd_atr_trend.strategy import long_entry_signal

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = OptimizedMacdAtrTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            risk_percent=2.0,
            atr_stop_multiplier=2.0,
            atr_take_profit_multiplier=5.0,
        )
        strategy = OptimizedMacdAtrTrend(config)
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_smoothing, 9)
        self.assertEqual(config.risk_percent, 2.0)
        self.assertIsInstance(strategy, OptimizedMacdAtrTrend)

    def test_signal_requires_cross_below_zero_and_bullish_bar(self) -> None:
        self.assertTrue(long_entry_signal(-2.0, -1.0, -0.5, -1.0, 99.0, 100.0, True))
        self.assertFalse(long_entry_signal(-2.0, -1.0, 0.5, 0.0, 99.0, 100.0, True))
        self.assertFalse(long_entry_signal(-2.0, -1.0, -0.5, -1.0, 101.0, 100.0, True))
        self.assertFalse(long_entry_signal(-2.0, -1.0, -0.5, -1.0, 99.0, 100.0, False))

    def test_atr_uses_wilder_smoothing(self) -> None:
        atr = _WilderAtr(5)
        for close in (10.0, 11.0, 12.0, 13.0, 14.0):
            atr.update(close + 1.0, close - 1.0, close)
        self.assertTrue(atr.initialized)
        self.assertEqual(atr.value, 2.0)
        atr.update(18.0, 14.0, 17.0)
        self.assertEqual(atr.value, 2.4)

    def test_brackets_are_fixed_offsets_from_signal_close(self) -> None:
        self.assertEqual(bracket_prices(100.0, 3.0, 2.0, 5.0), (94.0, 115.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = OptimizedMacdAtrTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_length=strategy_values["fast_length"],
            slow_length=strategy_values["slow_length"],
            signal_smoothing=strategy_values["signal_smoothing"],
            risk_percent=strategy_values["risk_percent"],
            atr_stop_multiplier=strategy_values["atr_stop_multiplier"],
            atr_take_profit_multiplier=strategy_values["atr_take_profit_multiplier"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_smoothing)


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
        result = OptimizedMacdAtrTrend._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return OptimizedMacdAtrTrendConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = OptimizedMacdAtrTrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=False, stop=90.0, take=120.0):
    calls = []
    stub = SimpleNamespace(
        signal_bar_type=BAR, instrument=object(), _atr=SimpleNamespace(value=5.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_stop_multiplier=2.0,
                               atr_take_profit_multiplier=5.0),
        portfolio=SimpleNamespace(is_flat=lambda i: not long, is_net_long=lambda i: long),
        _exit_pending=False, _stop_price=stop, _take_profit_price=take,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_bracket_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(OptimizedMacdAtrTrend, name), stub))
    return stub, calls


def test_atr_stop_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True)
    OptimizedMacdAtrTrend.on_bar(stub, _market_bar(100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_inside_brackets_holds_without_adding():
    stub, calls = _bar_stub(long=True, signal=True)
    OptimizedMacdAtrTrend.on_bar(stub, _market_bar(119.9, 90.1, 100.0))
    assert calls == []


def test_restart_without_bracket_state_closes_through_latch():
    stub, calls = _bar_stub(long=True, stop=0.0, take=0.0)
    OptimizedMacdAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending_then_enters():
    stub, calls = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    OptimizedMacdAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    OptimizedMacdAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)
    assert stub._stop_price == pytest.approx(90.0) and stub._take_profit_price == pytest.approx(125.0)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"atr_stop_multiplier": 0.05},
    {"fast_length": 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        OptimizedMacdAtrTrend(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
