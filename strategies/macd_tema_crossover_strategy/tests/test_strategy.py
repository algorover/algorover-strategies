import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.macd_tema_crossover_strategy as strategy_package
from strategies.macd_tema_crossover_strategy import MacdTemaCrossoverStrategy
from strategies.macd_tema_crossover_strategy import MacdTemaCrossoverStrategyConfig
from strategies.macd_tema_crossover_strategy.strategy import _Tema
from strategies.macd_tema_crossover_strategy.strategy import _crossed_above
from strategies.macd_tema_crossover_strategy.strategy import _crossed_below


class MacdTemaCrossoverStrategyTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = MacdTemaCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            short_period=12,
            long_period=26,
            smoothing_period=9,
        )

        strategy = MacdTemaCrossoverStrategy(config)

        self.assertEqual(strategy.config.short_period, 12)
        self.assertEqual(strategy.config.long_period, 26)
        self.assertEqual(strategy.config.smoothing_period, 9)

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]

        config = MacdTemaCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            short_period=strategy_values["short_period"],
            long_period=strategy_values["long_period"],
            smoothing_period=strategy_values["smoothing_period"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.short_period, config.long_period)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [MacdTemaCrossoverStrategyConfig])
        self.assertEqual(strategies, [MacdTemaCrossoverStrategy])

    def test_tema_matches_formula_after_initialization(self):
        indicator = _Tema(2)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertIsNone(values[0])
        self.assertAlmostEqual(values[-1], 4.078189300411522)

    def test_crosses_preserve_pine_equality_semantics(self):
        self.assertTrue(_crossed_above(1.0, 1.0, 2.0, 1.0))
        self.assertTrue(_crossed_below(1.0, 1.0, 0.0, 1.0))
        self.assertFalse(_crossed_above(1.0, 0.0, 2.0, 1.0))
        self.assertFalse(_crossed_below(0.0, 1.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
