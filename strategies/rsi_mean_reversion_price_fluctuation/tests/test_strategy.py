from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_mean_reversion_price_fluctuation.strategy import RsiMeanReversionPriceFluctuationConfig
from strategies.rsi_mean_reversion_price_fluctuation.strategy import averaging_levels
from strategies.rsi_mean_reversion_price_fluctuation.strategy import long_entry_signal
from strategies.rsi_mean_reversion_price_fluctuation.strategy import source_exit_price


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class SourceSemanticsTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiMeanReversionPriceFluctuationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.portfolio_percent, 15.0)
        self.assertEqual(config.moving_average_period, 100)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.oversold, 30.0)
        self.assertEqual(config.overbought, 70.0)
        self.assertEqual(config.take_profit_percent, 5.0)
        self.assertFalse(config.weekly_dca_enabled)
        self.assertEqual(config.weekly_dca_quote_amount, 40.0)

    def test_entry_requires_rsi_crossover_and_close_below_sma(self) -> None:
        self.assertTrue(
            long_entry_signal(
                previous_rsi=30.0,
                rsi=30.1,
                oversold=30.0,
                close=99.0,
                moving_average=100.0,
            )
        )
        self.assertFalse(
            long_entry_signal(
                previous_rsi=29.0,
                rsi=30.0,
                oversold=30.0,
                close=99.0,
                moving_average=100.0,
            )
        )
        self.assertFalse(
            long_entry_signal(
                previous_rsi=29.0,
                rsi=31.0,
                oversold=30.0,
                close=100.0,
                moving_average=100.0,
            )
        )

    def test_layers_preserve_source_percentages(self) -> None:
        self.assertEqual(
            averaging_levels(100.0, (2.0, 3.0, 5.0, 10.0, 16.0)),
            (100.0, 98.0, 97.0, 95.0, 90.0, 84.0),
        )

    def test_exit_price_switches_to_average_profit_target(self) -> None:
        self.assertEqual(
            source_exit_price(
                layer_price=98.0,
                close=100.0,
                average_price=100.0,
                profit_percent=5.0,
            ),
            103.0,
        )
        self.assertEqual(
            source_exit_price(
                layer_price=98.0,
                close=106.0,
                average_price=100.0,
                profit_percent=5.0,
            ),
            105.0,
        )


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        config = RsiMeanReversionPriceFluctuationConfig(
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.moving_average_period)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("rsi_mean_reversion_price_fluctuation", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)

    def test_python_sources_are_english_only(self) -> None:
        for source_path in PACKAGE_DIR.rglob("*.py"):
            source = source_path.read_text()
            self.assertNotRegex(source, r"[\u3400-\u9fff]", source_path.name)


if __name__ == "__main__":
    unittest.main()
