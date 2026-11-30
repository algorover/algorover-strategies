import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_bollinger_bands_quantitative as package
from strategies.rsi_bollinger_bands_quantitative.strategy import (
    RsiBollingerBandsQuantitativeStrategy,
)
from strategies.rsi_bollinger_bands_quantitative.strategy import (
    RsiBollingerBandsQuantitativeStrategyConfig,
)


class RsiBollingerBandsQuantitativeStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.rsi_bollinger_bands_quantitative")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.rsi_bollinger_bands_quantitative")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [RsiBollingerBandsQuantitativeStrategyConfig])
        self.assertEqual(concrete_strategies, [RsiBollingerBandsQuantitativeStrategy])
        self.assertEqual(
            package.__all__,
            [
                "RsiBollingerBandsQuantitativeStrategy",
                "RsiBollingerBandsQuantitativeStrategyConfig",
            ],
        )

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = RsiBollingerBandsQuantitativeStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            capital_percent=100.0,
            use_rsi=True,
            use_bollinger=True,
            bb_period=20,
            bb_multiplier=2.0,
            rsi_period=7,
            rsi_limit=30.0,
            max_entries=5,
            warmup_days=1,
        )

        self.assertEqual(config.capital_percent, 100.0)
        self.assertEqual(config.bb_period, 20)
        self.assertEqual(config.bb_multiplier, 2.0)
        self.assertEqual(config.rsi_period, 7)
        self.assertEqual(config.rsi_limit, 30.0)
        self.assertEqual(config.max_entries, 5)

    def test_source_signal_is_strict_and_long_only(self) -> None:
        signal = RsiBollingerBandsQuantitativeStrategy._source_signals

        self.assertEqual(
            signal(
                rsi=29.9,
                rsi_limit=30.0,
                low=89.9,
                lower=90.0,
                open_price=100.0,
                close=99.0,
                use_rsi=True,
                use_bollinger=True,
            ),
            (True, False),
        )
        self.assertEqual(
            signal(
                rsi=30.0,
                rsi_limit=30.0,
                low=90.0,
                lower=90.0,
                open_price=100.0,
                close=101.0,
                use_rsi=True,
                use_bollinger=True,
            ),
            (False, True),
        )

    def test_disabled_entry_filters_preserve_source_switches(self) -> None:
        self.assertEqual(
            RsiBollingerBandsQuantitativeStrategy._source_signals(
                rsi=None,
                rsi_limit=30.0,
                low=100.0,
                lower=None,
                open_price=101.0,
                close=100.0,
                use_rsi=False,
                use_bollinger=False,
            ),
            (True, False),
        )

    def test_lower_band_uses_population_standard_deviation(self) -> None:
        lower = RsiBollingerBandsQuantitativeStrategy._lower_band((1.0, 2.0, 3.0), 2.0)

        self.assertAlmostEqual(lower, 2.0 - 2.0 * (2.0 / 3.0) ** 0.5)

    def test_rsi_handles_pine_boundaries(self) -> None:
        value = RsiBollingerBandsQuantitativeStrategy._rsi_value

        self.assertEqual(value(1.0, 0.0), 100.0)
        self.assertEqual(value(0.0, 1.0), 0.0)
        self.assertEqual(value(1.0, 1.0), 50.0)
        self.assertIsNone(value(0.0, 0.0))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        root = Path(__file__).parents[1]
        document = json.loads((root / "configs" / "default.json").read_text())
        strategy_values = document["strategy"]
        config = RsiBollingerBandsQuantitativeStrategyConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        market = document["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertEqual(document["backtest"]["days"], 90)
        self.assertFalse(document["backtest"]["download"])

    def test_marketplace_uses_assigned_version(self) -> None:
        root = Path(__file__).parents[1]
        marketplace = json.loads((root / "marketplace.json").read_text())

        self.assertEqual(marketplace["markets"]["timeframes"], ["1-hour"])


if __name__ == "__main__":
    unittest.main()
