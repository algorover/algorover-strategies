from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.rsi_ma_multi_timeframe import RsiMaMultiTimeframeStrategy
from strategies.rsi_ma_multi_timeframe import RsiMaMultiTimeframeStrategyConfig
from strategies.rsi_ma_multi_timeframe.strategy import PineRsi
from strategies.rsi_ma_multi_timeframe.strategy import RsiMaMultiTimeframeSignal
from strategies.rsi_ma_multi_timeframe.strategy import protective_prices
from strategies.rsi_ma_multi_timeframe.strategy import simple_moving_average
from strategies.rsi_ma_multi_timeframe.strategy import weighted_moving_average


class IndicatorTest(unittest.TestCase):
    def test_moving_averages_match_source_definitions(self) -> None:
        self.assertEqual(simple_moving_average([1.0, 2.0, 6.0], 3), 3.0)
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_rsi_uses_wilder_seed_and_smoothing(self) -> None:
        indicator = PineRsi(3)
        values = [indicator.update(value) for value in [1.0, 2.0, 3.0, 2.0, 4.0]]
        self.assertIsNone(values[2])
        self.assertAlmostEqual(values[3], 100.0 * 2.0 / 3.0)
        self.assertAlmostEqual(values[4], 100.0 * (10.0 / 9.0) / (12.0 / 9.0))


class SignalTest(unittest.TestCase):
    def test_requires_simultaneous_price_and_rsi_crossovers(self) -> None:
        signal = RsiMaMultiTimeframeSignal(rsi_length=2, trend_ma_length=2, with_ma_length=2)
        actions = [signal.update(value) for value in [10, 9, 8, 9, 7, 10, 8, 6]]
        self.assertEqual([action for action in actions if action is not None], ["EXIT", "ENTER", "EXIT"])

    def test_protective_prices_preserve_source_percentages(self) -> None:
        stop_price, take_price = protective_prices(100.0, 3.0, 15.0)
        self.assertAlmostEqual(stop_price, 97.0)
        self.assertAlmostEqual(take_price, 115.0)


class ConfigAndPackageTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = RsiMaMultiTimeframeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.rsi_length, 9)
        self.assertEqual(config.rsi_mid_level, 50)
        self.assertEqual(config.rsi_overbought, 70)
        self.assertEqual(config.rsi_oversold, 30)
        self.assertEqual(config.price_ma_length, 3)
        self.assertEqual(config.trend_ma_length, 21)
        self.assertEqual(config.with_ma_length, 9)
        self.assertEqual(config.stop_loss_pct, 3.0)
        self.assertEqual(config.take_profit_pct, 15.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = RsiMaMultiTimeframeStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.spec.timedelta.total_seconds(), 2 * 60 * 60)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.rsi_ma_multi_timeframe as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {RsiMaMultiTimeframeStrategyConfig})
        self.assertEqual(strategy_types, {RsiMaMultiTimeframeStrategy})


if __name__ == "__main__":
    unittest.main()
