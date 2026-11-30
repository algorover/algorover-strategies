from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_divergence_trading_strategy as strategy_package
from strategies.rsi_divergence_trading_strategy.strategy import PineRsi
from strategies.rsi_divergence_trading_strategy.strategy import RsiDivergenceTradingStrategy
from strategies.rsi_divergence_trading_strategy.strategy import RsiDivergenceTradingStrategyConfig
from strategies.rsi_divergence_trading_strategy.strategy import confirmed_pivot_low
from strategies.rsi_divergence_trading_strategy.strategy import crossed_above
from strategies.rsi_divergence_trading_strategy.strategy import regular_bullish_divergence


class RsiDivergenceTradingStrategyTests(unittest.TestCase):
    def test_rsi_uses_wilder_seed_and_smoothing(self) -> None:
        rsi = PineRsi(3)
        values = [rsi.update(value) for value in (1.0, 2.0, 3.0, 2.0, 3.0)]
        self.assertEqual(values[:3], [None, None, None])
        self.assertAlmostEqual(values[3], 66.6666666667)
        self.assertAlmostEqual(values[4], 77.7777777778)

    def test_pivot_is_confirmed_after_right_hand_bars(self) -> None:
        self.assertTrue(confirmed_pivot_low((4.0, 3.0, 1.0, 2.0, 5.0), 2, 2))
        self.assertFalse(confirmed_pivot_low((4.0, 3.0, 2.0, 1.0, 5.0), 2, 2))
        self.assertFalse(confirmed_pivot_low((4.0, 3.0, 1.0, 1.0, 5.0), 2, 2))

    def test_regular_bullish_signal_preserves_price_and_rsi_direction(self) -> None:
        self.assertTrue(regular_bullish_divergence(35.0, 90.0, 30.0, 95.0, 5, 5, 60))
        self.assertFalse(regular_bullish_divergence(25.0, 90.0, 30.0, 95.0, 5, 5, 60))
        self.assertFalse(regular_bullish_divergence(35.0, 100.0, 30.0, 95.0, 5, 5, 60))
        self.assertFalse(regular_bullish_divergence(35.0, 90.0, 30.0, 95.0, 4, 5, 60))

    def test_exit_requires_rsi_cross_above_midpoint(self) -> None:
        self.assertTrue(crossed_above(50.0, 50.1, 50.0))
        self.assertFalse(crossed_above(49.0, 50.0, 50.0))
        self.assertFalse(crossed_above(51.0, 52.0, 50.0))

    def test_explicit_fmz_source_defaults_construct(self) -> None:
        config = RsiDivergenceTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_source="close",
            rsi_period=14,
            pivot_lookback_right=5,
            pivot_lookback_left=5,
            max_lookback_range=60,
            min_lookback_range=5,
            trade_regular_bullish=True,
            warmup_days=5,
        )
        strategy = RsiDivergenceTradingStrategy(config)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.pivot_lookback_right, 5)
        self.assertEqual(strategy.config.pivot_lookback_left, 5)
        self.assertEqual(strategy.config.max_lookback_range, 60)
        self.assertEqual(strategy.config.min_lookback_range, 5)

    def test_invalid_source_and_range_are_rejected(self) -> None:
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "rsi_source"):
            RsiDivergenceTradingStrategy(
                RsiDivergenceTradingStrategyConfig(**base, rsi_source="volume"),
            )
        with self.assertRaisesRegex(ValueError, "min_lookback_range"):
            RsiDivergenceTradingStrategy(
                RsiDivergenceTradingStrategyConfig(
                    **base,
                    min_lookback_range=61,
                    max_lookback_range=60,
                ),
            )

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [RsiDivergenceTradingStrategyConfig])
        self.assertEqual(strategies, [RsiDivergenceTradingStrategy])

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy = default["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = RsiDivergenceTradingStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        RsiDivergenceTradingStrategy(config)
        self.assertTrue(strategy["bar_type"].startswith(f"{strategy['instrument_id']}-"))
        self.assertLessEqual(strategy["min_lookback_range"], strategy["max_lookback_range"])
        self.assertEqual(default["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(default["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])
        self.assertFalse(default["backtest"]["download"])
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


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

from strategies.rsi_divergence_trading_strategy import strategy as strategy_module
from strategies.rsi_divergence_trading_strategy.strategy import RsiDivergenceTradingStrategy, RsiDivergenceTradingStrategyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-divergence-trading-strategy"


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
        result = RsiDivergenceTradingStrategy._qty(stub, 100.0)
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
    return RsiDivergenceTradingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiDivergenceTradingStrategy(_config())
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
Strategy_ = RsiDivergenceTradingStrategy


def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending, "long": long}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=8.0,
                               trade_regular_bullish=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False,
        _update_signals=lambda bar: signals,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_stop_hit"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_goes_through_sizing_and_not_while_long():
    stub, calls, _ = _bar_stub(signals=(True, False))
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(long=True, signals=(True, False))
    Strategy_.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)] and calls2 == []


def test_midpoint_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_uses_actual_average_entry_and_latches_until_flat():
    stub, calls, live = _bar_stub(long=True, avg_px_open=100.0, signals=(True, False))
    Strategy_.on_bar(stub, _market_bar(101.0, 92.01, 95.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    live["long"], live["positions"], live["pending"] = False, [], True
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 95.0)


def test_restart_position_stop_is_rebuilt_from_average_entry():
    # No per-entry state is stored: after a restart the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=50.0)
    Strategy_.on_bar(stub, _market_bar(51.0, 46.01, 47.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(51.0, 46.0, 47.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
