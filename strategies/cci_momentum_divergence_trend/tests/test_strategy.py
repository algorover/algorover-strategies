from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_momentum_divergence_trend as strategy_package
from strategies.cci_momentum_divergence_trend.strategy import CciMomentumDivergenceTrend
from strategies.cci_momentum_divergence_trend.strategy import CciMomentumDivergenceTrendConfig
from strategies.cci_momentum_divergence_trend.strategy import PineRsi
from strategies.cci_momentum_divergence_trend.strategy import crossed_zero
from strategies.cci_momentum_divergence_trend.strategy import pine_cci


class CciMomentumDivergenceTrendTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(pine_cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(pine_cci((2.0, 2.0, 2.0)), 0.0)

    def test_cross_is_symmetric_like_both_source_expressions(self) -> None:
        self.assertTrue(crossed_zero(-1.0, 1.0))
        self.assertTrue(crossed_zero(1.0, -1.0))
        self.assertTrue(crossed_zero(0.0, 1.0))
        self.assertFalse(crossed_zero(-1.0, 0.0))

    def test_rsi_uses_wilder_seed_and_smoothing(self) -> None:
        rsi = PineRsi(3)
        values = [rsi.update(close) for close in (1.0, 2.0, 3.0, 2.0, 3.0)]
        self.assertEqual(values[:3], [None, None, None])
        self.assertAlmostEqual(values[3], 66.6666666667)
        self.assertAlmostEqual(values[4], 77.7777777778)

    def test_invalid_source_and_thresholds_are_rejected(self) -> None:
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        with self.assertRaisesRegex(ValueError, "entry_signal_source"):
            CciMomentumDivergenceTrend(
                CciMomentumDivergenceTrendConfig(
                    instrument_id=instrument_id,
                    bar_type=bar_type,
                    entry_signal_source="Price",
                ),
            )
        with self.assertRaisesRegex(ValueError, "rsi_oversold"):
            CciMomentumDivergenceTrend(
                CciMomentumDivergenceTrendConfig(
                    instrument_id=instrument_id,
                    bar_type=bar_type,
                    rsi_oversold=70,
                    rsi_overbought=65,
                ),
            )

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        """Discovery exports exactly one concrete config and one strategy."""

        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciMomentumDivergenceTrendConfig])
        self.assertEqual(strategies, [CciMomentumDivergenceTrend])

    def test_default_config_and_marketplace_preserve_source_contract(self) -> None:
        """The package keeps the FMZ defaults and assigned Marketplace version."""

        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        strategy = default["strategy"]
        self.assertEqual(strategy["entry_signal_source"], "CCI")
        self.assertEqual(strategy["ccimom_length"], 10)
        self.assertIs(strategy["use_divergence"], True)
        self.assertEqual(strategy["rsi_overbought"], 65)
        self.assertEqual(strategy["rsi_oversold"], 35)
        self.assertEqual(strategy["rsi_length"], 14)
        self.assertEqual(strategy["order_quantity"], 1.0)
        self.assertEqual(strategy["warmup_days"], 2)
        self.assertEqual(
            strategy["bar_type"],
            f"{strategy['instrument_id']}-1-HOUR-LAST-EXTERNAL",
        )


if __name__ == "__main__":
    unittest.main()
