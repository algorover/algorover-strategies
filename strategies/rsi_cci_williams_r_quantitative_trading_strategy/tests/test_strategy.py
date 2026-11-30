from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import PineCci
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import PineRsi
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import PineWilliamsR
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import RsiCciWilliamsRQuantitativeTradingConfig
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import bracket_prices
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import bracket_touched
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import entry_signal


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = RsiCciWilliamsRQuantitativeTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(
            (
                config.rsi_period,
                config.cci_period,
                config.williams_period,
                config.rsi_oversold,
                config.rsi_overbought,
                config.cci_oversold,
                config.cci_overbought,
                config.williams_oversold,
                config.williams_overbought,
                config.take_profit_pct,
                config.stop_loss_pct,
            ),
            (14, 20, 14, 25.0, 75.0, -130.0, 130.0, -85.0, -15.0, 1.2, 0.45),
        )


class SourceIndicatorTest(unittest.TestCase):
    def test_rsi_initializes_after_source_period_changes(self) -> None:
        indicator = PineRsi(3)
        for close in (1.0, 2.0, 3.0):
            indicator.update(close)
            self.assertFalse(indicator.initialized)
        indicator.update(4.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 100.0)

    def test_cci_uses_source_close_and_mean_deviation(self) -> None:
        indicator = PineCci(3)
        indicator.update(1.0)
        indicator.update(2.0)
        indicator.update(3.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0)

    def test_williams_r_uses_current_rolling_extremes(self) -> None:
        indicator = PineWilliamsR(3)
        indicator.update(10.0, 5.0, 7.0)
        indicator.update(12.0, 6.0, 8.0)
        indicator.update(11.0, 4.0, 10.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, -25.0)


class SourceSignalTest(unittest.TestCase):
    def test_entry_signals_preserve_direction_and_strict_boundaries(self) -> None:
        common = {
            "rsi_oversold": 25.0,
            "rsi_overbought": 75.0,
            "cci_oversold": -130.0,
            "cci_overbought": 130.0,
            "williams_oversold": -85.0,
            "williams_overbought": -15.0,
        }
        self.assertEqual(entry_signal(rsi=24.0, cci=-131.0, williams_r=-86.0, **common), 1)
        self.assertEqual(entry_signal(rsi=76.0, cci=131.0, williams_r=-14.0, **common), -1)
        self.assertEqual(entry_signal(rsi=25.0, cci=-131.0, williams_r=-86.0, **common), 0)

    def test_brackets_preserve_long_and_short_percentages(self) -> None:
        long_take, long_stop = bracket_prices(100.0, 1, 1.2, 0.45)
        short_take, short_stop = bracket_prices(100.0, -1, 1.2, 0.45)
        self.assertAlmostEqual(long_take, 101.2)
        self.assertAlmostEqual(long_stop, 99.55)
        self.assertAlmostEqual(short_take, 98.8)
        self.assertAlmostEqual(short_stop, 100.45)
        self.assertTrue(
            bracket_touched(
                side=1,
                high=101.2,
                low=100.0,
                take_profit=101.2,
                stop_loss=99.55,
            )
        )
        self.assertTrue(
            bracket_touched(
                side=-1,
                high=100.45,
                low=99.0,
                take_profit=98.8,
                stop_loss=100.45,
            )
        )


class RecommendedPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = RsiCciWilliamsRQuantitativeTradingConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertLess(config.cci_oversold, config.cci_overbought)
        self.assertLess(config.williams_oversold, config.williams_overbought)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_cci_williams_r_quantitative_trading_strategy import strategy as strategy_module
from strategies.rsi_cci_williams_r_quantitative_trading_strategy.strategy import RsiCciWilliamsRQuantitativeTradingStrategy, RsiCciWilliamsRQuantitativeTradingConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-cci-williams-r-quantitative-trading-strategy"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiCciWilliamsRQuantitativeTradingStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiCciWilliamsRQuantitativeTradingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiCciWilliamsRQuantitativeTradingStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
Strategy_ = RsiCciWilliamsRQuantitativeTradingStrategy


class _Ind:
    def __init__(self, value):
        self.value = value
        self.initialized = value is not None

    def update(self, *args):
        pass


def _stub(*, side=0, pending=False, avg_px_open=100.0, open_positions=None, signal=(10.0, -200.0, -95.0)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if side else []
    live = {"side": side, "pending": pending,
            "positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"]}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT}),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        rsi=_Ind(signal[0]), cci=_Ind(signal[1]), williams_r=_Ind(signal[2]),
        _entry_pending=0, _exit_pending=False, _take_profit=None, _stop_loss=None,
        _current_side=lambda: live["side"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_rebuild_brackets", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_with_brackets_from_signal_close():
    stub, calls, _ = _stub()
    Strategy_._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", 1, 100.0)]
    assert stub._entry_pending == 1
    assert stub._take_profit == pytest.approx(101.2) and stub._stop_loss == pytest.approx(99.55)


def test_bracket_touch_cancels_and_closes_reduce_only_then_latches():
    stub, calls, live = _stub(side=1)
    stub._take_profit, stub._stop_loss = 101.2, 99.55
    Strategy_._process_bar(stub, _bar(100.5, 99.55, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still exposed: keep closing, never enter.
    Strategy_._process_bar(stub, _bar(100.5, 99.9, 100.0), allow_orders=True)
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    # Flat but the close order is still pending: no entry and the latch holds.
    live["side"], live["positions"], live["pending"] = 0, [], True
    Strategy_._process_bar(stub, _bar(100.5, 99.9, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    Strategy_._process_bar(stub, _bar(100.5, 99.9, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 100.0)


def test_restart_position_rebuilds_brackets_from_average_entry():
    stub, calls, _ = _stub(side=-1, avg_px_open=200.0)
    Strategy_._process_bar(stub, _bar(200.5, 199.0, 200.0), allow_orders=True)
    assert calls == []
    assert stub._stop_loss == pytest.approx(200.9) and stub._take_profit == pytest.approx(197.6)
    Strategy_._process_bar(stub, _bar(200.9, 199.0, 200.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(side=1, open_positions=[])
    Strategy_._process_bar(stub, _bar(100.5, 99.9, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_no_entry_while_in_position_or_order_pending():
    stub, calls, _ = _stub(side=1)
    stub._take_profit, stub._stop_loss = 150.0, 50.0
    Strategy_._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    stub2, calls2, _ = _stub(pending=True)
    Strategy_._process_bar(stub2, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [] and calls2 == []


def test_rejected_sizing_does_not_arm_brackets():
    stub, calls, _ = _stub()
    stub._submit_entry = lambda side, price: False
    Strategy_._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._entry_pending == 0 and stub._take_profit is None


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"stop_loss_pct": 0.001},
    {"stop_loss_pct": 100.0},
    {"take_profit_pct": 0.001},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
