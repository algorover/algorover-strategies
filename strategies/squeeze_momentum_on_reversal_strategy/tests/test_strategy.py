from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.squeeze_momentum_on_reversal_strategy import (
    SqueezeMomentumOnReversalStrategy,
)
from strategies.squeeze_momentum_on_reversal_strategy import (
    SqueezeMomentumOnReversalStrategyConfig,
)
from strategies.squeeze_momentum_on_reversal_strategy import __all__
from strategies.squeeze_momentum_on_reversal_strategy.strategy import (
    pine_linear_regression,
)
from strategies.squeeze_momentum_on_reversal_strategy.strategy import reversal_signal


class SignalTests(unittest.TestCase):
    def test_linear_regression_returns_newest_fitted_value(self) -> None:
        self.assertEqual(pine_linear_regression([1.0, 3.0, 5.0]), 5.0)
        self.assertEqual(pine_linear_regression([4.0]), 4.0)

    def test_negative_momentum_reversal_enters_long(self) -> None:
        self.assertEqual(reversal_signal(-3.0, -2.0, 0.5), OrderSide.BUY)
        self.assertIsNone(reversal_signal(-2.0, -3.0, 0.5))

    def test_positive_momentum_reversal_enters_short(self) -> None:
        self.assertEqual(reversal_signal(3.0, 2.0, 0.5), OrderSide.SELL)
        self.assertIsNone(reversal_signal(2.0, 3.0, 0.5))

    def test_strength_threshold_is_strict(self) -> None:
        self.assertIsNone(reversal_signal(-2.0, -0.5, 0.5))
        self.assertIsNone(reversal_signal(2.0, 0.5, 0.5))


class PackageTests(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = SqueezeMomentumOnReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_mult, 2.0)
        self.assertEqual(config.kc_length, 20)
        self.assertEqual(config.kc_mult, 1.5)
        self.assertEqual(config.reversal_strength, 0.0018)
        self.assertTrue(config.use_true_range)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_values = preset["strategy"]
        config = SqueezeMomentumOnReversalStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertEqual(market["venue"], config.instrument_id.venue.value)
        self.assertFalse(preset["backtest"]["download"])

    def test_package_exports_one_config_and_one_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "SqueezeMomentumOnReversalStrategy",
                "SqueezeMomentumOnReversalStrategyConfig",
            ],
        )
        self.assertTrue(
            issubclass(SqueezeMomentumOnReversalStrategyConfig, StrategyConfig)
        )
        self.assertTrue(issubclass(SqueezeMomentumOnReversalStrategy, Strategy))

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy("squeeze_momentum_on_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, SqueezeMomentumOnReversalStrategy)
        self.assertIs(
            resolved.config_cls,
            SqueezeMomentumOnReversalStrategyConfig,
        )


if __name__ == "__main__":
    unittest.main()
