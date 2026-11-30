from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.directional_movement_index_dual_direction_trading_strategy import (
    DirectionalMovementIndexDualDirectionTradingStrategy,
)
from strategies.directional_movement_index_dual_direction_trading_strategy import (
    DirectionalMovementIndexDualDirectionTradingStrategyConfig,
)
from strategies.directional_movement_index_dual_direction_trading_strategy.strategy import (
    DirectionalMovementSignalEngine,
)


class SignalEngineTest(unittest.TestCase):
    def test_first_bar_uses_pine_nz_zero_initialization(self) -> None:
        engine = DirectionalMovementSignalEngine(length=14, limit_percent=3.0)
        self.assertEqual(engine.update(high=100.0, low=90.0, close=95.0), 1)

    def test_threshold_equality_retains_previous_trend(self) -> None:
        engine = DirectionalMovementSignalEngine(length=1, limit_percent=100.0)
        engine.trend = -1
        self.assertEqual(engine.update(high=100.0, low=90.0, close=95.0), -1)

    def test_downward_movement_reverses_to_short(self) -> None:
        engine = DirectionalMovementSignalEngine(length=1, limit_percent=3.0)
        self.assertEqual(engine.update(high=100.0, low=90.0, close=95.0), 1)
        self.assertEqual(engine.update(high=90.0, low=70.0, close=75.0), -1)

    def test_small_di_difference_retains_direction(self) -> None:
        engine = DirectionalMovementSignalEngine(length=1, limit_percent=3.0)
        self.assertEqual(engine.update(high=100.0, low=90.0, close=95.0), 1)
        self.assertEqual(engine.update(high=100.0, low=90.0, close=95.0), 1)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DirectionalMovementIndexDualDirectionTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.limit_percent, 3.0)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertTrue(config.enable_long)
        self.assertTrue(config.enable_short)
        self.assertEqual((config.from_year, config.from_month, config.from_day), (1900, 1, 1))
        self.assertEqual((config.to_year, config.to_month, config.to_day), (2100, 12, 31))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DirectionalMovementIndexDualDirectionTradingStrategyConfig(
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source daily timeframe"):
            DirectionalMovementIndexDualDirectionTradingStrategy(
                DirectionalMovementIndexDualDirectionTradingStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
                    ),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.directional_movement_index_dual_direction_trading_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DirectionalMovementIndexDualDirectionTradingStrategyConfig])
        self.assertEqual(strategies, [DirectionalMovementIndexDualDirectionTradingStrategy])


if __name__ == "__main__":
    unittest.main()
