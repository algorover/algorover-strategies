from __future__ import annotations

import json
import inspect
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.bollinger_bands_rsi_combination import __all__
from strategies.bollinger_bands_rsi_combination.strategy import BollingerBandsRsiCombinationConfig
from strategies.bollinger_bands_rsi_combination.strategy import BollingerBandsRsiCombinationStrategy
from strategies.bollinger_bands_rsi_combination.strategy import SourceBollingerBands
from strategies.bollinger_bands_rsi_combination.strategy import source_signals


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_standard_deviation(self) -> None:
        indicator = SourceBollingerBands(length=3, standard_deviations=2.0)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.0 * deviation)

    def test_bollinger_retains_previous_dynamic_bands(self) -> None:
        indicator = SourceBollingerBands(length=2, standard_deviations=2.0)
        indicator.update(10.0)
        indicator.update(12.0)
        lower = indicator.lower
        upper = indicator.upper
        indicator.update(11.0)
        self.assertEqual(indicator.previous_lower, lower)
        self.assertEqual(indicator.previous_upper, upper)


class SourceSignalTest(unittest.TestCase):
    def test_buy_requires_strict_close_crossover_and_oversold_rsi(self) -> None:
        signals = source_signals(
            previous_close=90.0,
            close=96.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            rsi=29.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (True, False))

    def test_sell_requires_strict_close_crossunder_and_overbought_rsi(self) -> None:
        signals = source_signals(
            previous_close=110.0,
            close=104.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            rsi=71.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (False, True))

    def test_rsi_thresholds_are_strict(self) -> None:
        common = {
            "previous_close": 90.0,
            "close": 96.0,
            "previous_lower": 90.0,
            "lower": 95.0,
            "previous_upper": 110.0,
            "upper": 105.0,
            "rsi_overbought": 70.0,
            "rsi_oversold": 30.0,
        }
        self.assertEqual(source_signals(**common, rsi=30.0), (False, False))

    def test_crossing_requires_previous_bar_on_other_side(self) -> None:
        signals = source_signals(
            previous_close=91.0,
            close=96.0,
            previous_lower=90.0,
            lower=95.0,
            previous_upper=110.0,
            upper=105.0,
            rsi=29.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual(signals, (False, False))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["BollingerBandsRsiCombinationConfig", "BollingerBandsRsiCombinationStrategy"],
        )
        self.assertTrue(issubclass(BollingerBandsRsiCombinationConfig, StrategyConfig))
        self.assertTrue(issubclass(BollingerBandsRsiCombinationStrategy, Strategy))

    def test_config_preserves_source_numeric_defaults(self) -> None:
        config = BollingerBandsRsiCombinationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.1,
            max_equivalent_leverage=10.0,
        )
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.standard_deviations, 2.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.warmup_days, 21)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.max_total_exposure_fraction, 0.1)
        self.assertEqual(config.max_equivalent_leverage, 10.0)
        self.assertEqual(config.max_hold_bars, 30)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerBandsRsiCombinationStrategy)
        self.assertIn("sizing_snapshot(self, close)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)

    def test_marketplace_keeps_assigned_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["markets"]["timeframes"], ["1-day"])
        self.assertIn("benchmark", metadata)
        roles = {item["name"]: item["role"] for item in metadata["parameter_definitions"]}
        self.assertEqual(roles["max_total_exposure_fraction"], "strategy_private")
        self.assertEqual(roles["max_equivalent_leverage"], "public_runtime")


if __name__ == "__main__":
    unittest.main()
