from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_cross_period_trading_strategy as strategy_package
from strategies.macd_cross_period_trading_strategy.strategy import MacdCrossPeriodTradingStrategyConfig
from strategies.macd_cross_period_trading_strategy.strategy import _MoneyFlowIndex
from strategies.macd_cross_period_trading_strategy.strategy import crossed_above
from strategies.macd_cross_period_trading_strategy.strategy import entry_requested
from strategies.macd_cross_period_trading_strategy.strategy import stop_requested


class SignalRulesTest(unittest.TestCase):
    def test_crossover_matches_completed_bar_semantics(self) -> None:
        self.assertTrue(crossed_above(1.0, 1.0, 2.0, 1.5))
        self.assertFalse(crossed_above(2.0, 1.0, 3.0, 2.0))

    def test_long_entry_preserves_trend_gate_and_optional_filters(self) -> None:
        values = {
            "macd_cross": True,
            "mfi_cross": False,
            "upward_trend": True,
            "rsi_value": 45.0,
            "rsi_limit": 100.0,
            "close": 101.0,
            "trend_value": 0.0,
            "atr": 2.0,
            "min_atr": 0.0,
        }
        self.assertTrue(entry_requested(**values))
        self.assertFalse(entry_requested(**{**values, "upward_trend": False}))
        self.assertFalse(entry_requested(**{**values, "rsi_limit": 40.0}))

    def test_mfi_cross_can_trigger_only_inside_upward_trend(self) -> None:
        values = {
            "macd_cross": False,
            "mfi_cross": True,
            "upward_trend": True,
            "rsi_value": 45.0,
            "rsi_limit": 100.0,
            "close": 101.0,
            "trend_value": 0.0,
            "atr": 2.0,
            "min_atr": 0.0,
        }
        self.assertTrue(entry_requested(**values))
        self.assertFalse(entry_requested(**{**values, "upward_trend": False}))

    def test_fixed_and_atr_stops_keep_source_direction(self) -> None:
        common = {
            "entry_high": 101.0,
            "entry_price": 100.0,
            "atr": 2.0,
            "atr_multiplier": 2.0,
            "fixed_stop_loss_pct": 8.0,
        }
        self.assertTrue(stop_requested(close=96.9, **common))
        self.assertFalse(stop_requested(close=97.1, **common))
        self.assertTrue(stop_requested(close=91.9, **{**common, "atr": 10.0}))

    def test_money_flow_uses_volume_weighted_typical_price(self) -> None:
        indicator = _MoneyFlowIndex(3)
        indicator.update_raw(10.0, 1.0)
        indicator.update_raw(11.0, 2.0)
        indicator.update_raw(9.0, 1.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value, 100.0 - 100.0 / (1.0 + 22.0 / 9.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdCrossPeriodTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            ribbon_period=19,
            fast_length=7,
            slow_length=23,
            signal_length=10,
            mfi_length=15,
            mfi_lower=12.0,
            mfi_upper=80.0,
            take_profit_pct=4.0,
            trailing_deviation_pct=0.5,
            fixed_stop_loss_pct=8.0,
            min_atr=0.0,
            trend_length=3,
            rsi_length=34,
            rsi_buy_below=50.0,
        )
        self.assertEqual(config.fast_length, 7)
        self.assertEqual(config.fixed_stop_loss_pct, 8.0)
        self.assertEqual(config.mfi_lower, 12.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdCrossPeriodTradingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.atr_period * 5)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_cross_period_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdCrossPeriodTradingStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdCrossPeriodTradingStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdCrossPeriodTradingStrategy", "MacdCrossPeriodTradingStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-cross-period-trading-strategy")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
