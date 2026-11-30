import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_reversal_cross_momentum_profit_target import RsiReversalCrossMomentumProfitTargetStrategy
from strategies.rsi_reversal_cross_momentum_profit_target import RsiReversalCrossMomentumProfitTargetStrategyConfig
from strategies.rsi_reversal_cross_momentum_profit_target.strategy import profit_target_price_delta
from strategies.rsi_reversal_cross_momentum_profit_target.strategy import source_signals


class RsiReversalCrossMomentumProfitTargetStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.rsi_reversal_cross_momentum_profit_target",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "RsiReversalCrossMomentumProfitTargetStrategy",
                "RsiReversalCrossMomentumProfitTargetStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(RsiReversalCrossMomentumProfitTargetStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiReversalCrossMomentumProfitTargetStrategy, Strategy))
        descriptor = resolve_strategy("rsi_reversal_cross_momentum_profit_target", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, RsiReversalCrossMomentumProfitTargetStrategy)
        self.assertIs(descriptor.config_cls, RsiReversalCrossMomentumProfitTargetStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = RsiReversalCrossMomentumProfitTargetStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=14,
            overbought_level=70.0,
            oversold_level=30.0,
            entry_overbought=69.0,
            entry_oversold=31.0,
            profit_target_usd=2000.0,
            trade_size=2.0,
            point_value=1.0,
            warmup_days=1,
        )
        self.assertIsInstance(RsiReversalCrossMomentumProfitTargetStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiReversalCrossMomentumProfitTargetStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.entry_oversold, config.oversold_level)
        self.assertLess(config.entry_overbought, config.overbought_level)

    def test_long_signal_requires_prior_oversold_cross(self) -> None:
        no_arm = source_signals(
            previous_rsi=30.0,
            current_rsi=32.0,
            last_oversold_cross_rsi=None,
            last_overbought_cross_rsi=None,
            oversold_level=30.0,
            overbought_level=70.0,
            entry_oversold=31.0,
            entry_overbought=69.0,
        )
        self.assertFalse(no_arm[0])
        armed = source_signals(
            previous_rsi=31.0,
            current_rsi=29.0,
            last_oversold_cross_rsi=None,
            last_overbought_cross_rsi=None,
            oversold_level=30.0,
            overbought_level=70.0,
            entry_oversold=31.0,
            entry_overbought=69.0,
        )
        long_entry = source_signals(
            previous_rsi=30.0,
            current_rsi=32.0,
            last_oversold_cross_rsi=armed[2],
            last_overbought_cross_rsi=armed[3],
            oversold_level=30.0,
            overbought_level=70.0,
            entry_oversold=31.0,
            entry_overbought=69.0,
        )
        self.assertTrue(long_entry[0])
        self.assertFalse(long_entry[1])

    def test_short_signal_requires_prior_overbought_cross(self) -> None:
        armed = source_signals(
            previous_rsi=69.0,
            current_rsi=71.0,
            last_oversold_cross_rsi=None,
            last_overbought_cross_rsi=None,
            oversold_level=30.0,
            overbought_level=70.0,
            entry_oversold=31.0,
            entry_overbought=69.0,
        )
        short_entry = source_signals(
            previous_rsi=70.0,
            current_rsi=68.0,
            last_oversold_cross_rsi=armed[2],
            last_overbought_cross_rsi=armed[3],
            oversold_level=30.0,
            overbought_level=70.0,
            entry_oversold=31.0,
            entry_overbought=69.0,
        )
        self.assertFalse(short_entry[0])
        self.assertTrue(short_entry[1])

    def test_profit_target_preserves_source_tick_formula(self) -> None:
        self.assertEqual(
            profit_target_price_delta(
                profit_target_usd=2000.0,
                point_value=1.0,
                trade_size=2.0,
                tick_size=0.1,
            ),
            100.0,
        )

if __name__ == "__main__":
    unittest.main()
