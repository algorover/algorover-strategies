import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.jbravo_quantitative_trend_strategy as package
from strategies.jbravo_quantitative_trend_strategy import JBravoQuantitativeTrendStrategy
from strategies.jbravo_quantitative_trend_strategy import JBravoQuantitativeTrendStrategyConfig


class JBravoQuantitativeTrendStrategyTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [JBravoQuantitativeTrendStrategyConfig])
        self.assertEqual(strategies, [JBravoQuantitativeTrendStrategy])

    def test_source_defaults_construct(self):
        config = JBravoQuantitativeTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.ema_period, 20)
        self.assertEqual(config.order_fraction, 0.639246)
        self.assertEqual(config.warmup_days, 182)

    def test_signal_direction_matches_fmz_level_conditions(self):
        self.assertEqual(
            JBravoQuantitativeTrendStrategy._desired_side(101.0, 100.0),
            OrderSide.BUY,
        )
        self.assertEqual(
            JBravoQuantitativeTrendStrategy._desired_side(99.0, 100.0),
            OrderSide.SELL,
        )
        self.assertIsNone(JBravoQuantitativeTrendStrategy._desired_side(100.0, 100.0))

    def test_ema_uses_pine_recursive_seed_and_alpha(self):
        first = JBravoQuantitativeTrendStrategy._next_ema(100.0, None, 20)
        second = JBravoQuantitativeTrendStrategy._next_ema(121.0, first, 20)

        self.assertEqual(first, 100.0)
        self.assertAlmostEqual(second, 102.0)

    def test_daily_vwap_uses_hlc3_and_resets_each_bar(self):
        config = JBravoQuantitativeTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = JBravoQuantitativeTrendStrategy(config)

        def price(value):
            return SimpleNamespace(as_double=lambda: value)

        first_bar = SimpleNamespace(
            high=price(110.0),
            low=price(90.0),
            close=price(100.0),
            volume=price(10.0),
            ts_event=1_700_000_000_000_000_000,
        )
        second_bar = SimpleNamespace(
            high=price(130.0),
            low=price(100.0),
            close=price(115.0),
            volume=price(20.0),
            ts_event=1_700_086_400_000_000_000,
        )

        first_vwap, _ = strategy._update_indicators(first_bar)
        second_vwap, _ = strategy._update_indicators(second_bar)

        self.assertEqual(first_vwap, 100.0)
        self.assertEqual(second_vwap, 115.0)

    def test_metadata_keeps_assigned_version_and_daily_bar(self):
        package_dir = Path(__file__).resolve().parents[1]
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        config = json.loads((package_dir / "configs" / "default.json").read_text())

        self.assertEqual(marketplace["slug"], "jbravo-quantitative-trend-strategy")
        self.assertEqual(
            config["strategy"]["bar_type"],
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )


if __name__ == "__main__":
    unittest.main()
