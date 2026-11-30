from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.amazing_price_breakout_strategy import __all__
from strategies.amazing_price_breakout_strategy.strategy import AmazingPriceBreakoutStrategyConfig
from strategies.amazing_price_breakout_strategy.strategy import PriceBreakoutModel
from strategies.amazing_price_breakout_strategy.strategy import protective_stop_touched


class PriceBreakoutModelTest(unittest.TestCase):
    def test_explicit_source_defaults_and_wilder_values_are_available(self) -> None:
        config = AmazingPriceBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            atr_multiplier=0.75,
            fast_ma_length=15,
            slow_ma_length=30,
            rsi_threshold=50.0,
            order_fraction=0.10,
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.atr_multiplier, 0.75)
        self.assertEqual(config.fast_ma_length, 15)
        self.assertEqual(config.slow_ma_length, 30)
        self.assertEqual(config.rsi_threshold, 50.0)

        model = PriceBreakoutModel(14, 0.75, 15, 30, 50.0)
        signal = None
        for price in range(1, 16):
            value = float(price)
            signal = model.update(value - 0.25, value, value - 0.5, value)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.rsi, 100.0)
        self.assertAlmostEqual(signal.atr, 0.7251275510204083)
        self.assertIsNone(signal.slow_sma)

    def test_bullish_signal_uses_previous_close_against_current_sma(self) -> None:
        model = PriceBreakoutModel(length=2, atr_multiplier=0.75, fast_ma_length=3, slow_ma_length=4)
        model.update(7.0, 8.0, 7.0, 8.0)
        model.update(13.0, 13.0, 11.0, 12.0)
        signal = model.update(12.5, 14.0, 12.0, 14.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.entry_side, "BUY")
        self.assertAlmostEqual(signal.stop_price, 14.0 - signal.atr)

    def test_bearish_signal_preserves_direction(self) -> None:
        model = PriceBreakoutModel(length=2, atr_multiplier=0.75, fast_ma_length=3, slow_ma_length=4)
        model.update(20.0, 21.0, 19.0, 20.0)
        model.update(11.0, 12.0, 11.0, 12.0)
        signal = model.update(11.5, 12.0, 8.0, 9.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.entry_side, "SELL")
        self.assertAlmostEqual(signal.stop_price, 9.0 + signal.atr)

    def test_stop_touch_is_side_specific(self) -> None:
        self.assertTrue(protective_stop_touched("LONG", 95.0, 101.0, 94.0))
        self.assertFalse(protective_stop_touched("LONG", 95.0, 101.0, 96.0))
        self.assertTrue(protective_stop_touched("SHORT", 105.0, 106.0, 99.0))
        self.assertFalse(protective_stop_touched("SHORT", 105.0, 104.0, 99.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.amazing_price_breakout_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_values = defaults["strategy"]
        config = AmazingPriceBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{key: value for key, value in strategy_values.items() if key not in {"instrument_id", "bar_type"}},
        )
        market = defaults["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(market["venue"], "BINANCE")


if __name__ == "__main__":
    unittest.main()
