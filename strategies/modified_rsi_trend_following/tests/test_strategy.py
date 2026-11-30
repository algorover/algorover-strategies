import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.modified_rsi_trend_following import ModifiedRsiTrendFollowingStrategy
from strategies.modified_rsi_trend_following import ModifiedRsiTrendFollowingStrategyConfig
from strategies.modified_rsi_trend_following.strategy import modified_rsi_signals
from strategies.modified_rsi_trend_following.strategy import update_ema


class ModifiedRsiTrendFollowingStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.modified_rsi_trend_following", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            [
                "ModifiedRsiTrendFollowingStrategy",
                "ModifiedRsiTrendFollowingStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(ModifiedRsiTrendFollowingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(ModifiedRsiTrendFollowingStrategy, Strategy))
        descriptor = resolve_strategy("modified_rsi_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, ModifiedRsiTrendFollowingStrategy)
        self.assertIs(descriptor.config_cls, ModifiedRsiTrendFollowingStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = ModifiedRsiTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            price_ema_period=13,
            rsi_period=14,
            signal_ema_period=5,
            fast_ema_period=20,
            slow_ema_period=50,
            trade_size=1.0,
            warmup_days=60,
        )
        self.assertIsInstance(ModifiedRsiTrendFollowingStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = ModifiedRsiTrendFollowingStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_period)

    def test_signal_crosses_preserve_source_direction(self) -> None:
        self.assertEqual(modified_rsi_signals(49.0, 50.0, 52.0, 51.0), (True, False))
        self.assertEqual(modified_rsi_signals(51.0, 50.0, 48.0, 49.0), (False, True))
        self.assertEqual(modified_rsi_signals(51.0, 50.0, 52.0, 51.0), (False, False))
        self.assertEqual(modified_rsi_signals(None, None, 52.0, 51.0), (False, False))

    def test_ema_formula_matches_source(self) -> None:
        self.assertEqual(update_ema(None, 100.0, 13), 100.0)
        self.assertAlmostEqual(update_ema(100.0, 107.0, 13), 101.0)

if __name__ == "__main__":
    unittest.main()
