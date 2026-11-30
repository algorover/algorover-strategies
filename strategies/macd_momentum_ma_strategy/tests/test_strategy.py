from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_momentum_ma_strategy as strategy_package
from strategies.macd_momentum_ma_strategy.strategy import MacdMomentumMaStrategyConfig
from strategies.macd_momentum_ma_strategy.strategy import entry_direction
from strategies.macd_momentum_ma_strategy.strategy import true_range


class SignalRulesTest(unittest.TestCase):
    def test_long_signal_uses_sma_cross_and_macd_level_confirmation(self) -> None:
        direction = entry_direction(
            previous_close=99.0,
            close=102.0,
            previous_sma=100.0,
            sma=101.0,
            macd=1.0,
            signal=0.5,
        )
        self.assertEqual(direction, "LONG")

    def test_short_signal_uses_sma_cross_and_macd_level_confirmation(self) -> None:
        direction = entry_direction(
            previous_close=101.0,
            close=98.0,
            previous_sma=100.0,
            sma=99.0,
            macd=-1.0,
            signal=-0.5,
        )
        self.assertEqual(direction, "SHORT")

    def test_macd_confirmation_does_not_require_a_macd_crossover(self) -> None:
        direction = entry_direction(
            previous_close=99.0,
            close=102.0,
            previous_sma=100.0,
            sma=101.0,
            macd=2.0,
            signal=1.0,
        )
        self.assertEqual(direction, "LONG")

    def test_true_range_preserves_gap_component(self) -> None:
        self.assertEqual(true_range(110.0, 105.0, 100.0), 10.0)
        self.assertEqual(true_range(110.0, 105.0, None), 5.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMomentumMaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_length=20,
            atr_multiplier=0.75,
            sma_period=32,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
        )
        self.assertEqual(config.atr_length, 20)
        self.assertEqual(config.atr_multiplier, 0.75)
        self.assertEqual(config.sma_period, 32)
        self.assertEqual(config.macd_fast_period, 12)
        self.assertEqual(config.macd_slow_period, 26)
        self.assertEqual(config.macd_signal_period, 9)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMomentumMaStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)

    def test_invalid_macd_period_order_is_rejected(self) -> None:
        config = MacdMomentumMaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            macd_fast_period=26,
            macd_slow_period=12,
        )
        with self.assertRaisesRegex(ValueError, "fast period"):
            strategy_package.MacdMomentumMaStrategy(config)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_momentum_ma_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdMomentumMaStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdMomentumMaStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdMomentumMaStrategy", "MacdMomentumMaStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-momentum-ma-strategy")


if __name__ == "__main__":
    unittest.main()
