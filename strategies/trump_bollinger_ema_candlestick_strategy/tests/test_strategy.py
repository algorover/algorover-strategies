from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.trump_bollinger_ema_candlestick_strategy import __all__
from strategies.trump_bollinger_ema_candlestick_strategy.strategy import TrumpBollingerEmaCandlestickStrategy
from strategies.trump_bollinger_ema_candlestick_strategy.strategy import TrumpBollingerEmaCandlestickStrategyConfig
from strategies.trump_bollinger_ema_candlestick_strategy.strategy import daily_prediction


class SignalTest(unittest.TestCase):
    def test_positive_change_selects_long_and_negative_change_selects_short(self) -> None:
        self.assertEqual(daily_prediction(101.0, 100.0, None, 0.0001), OrderSide.BUY)
        self.assertEqual(daily_prediction(99.0, 100.0, None, 0.0001), OrderSide.SELL)

    def test_deadband_persists_previous_prediction(self) -> None:
        self.assertEqual(
            daily_prediction(100.005, 100.0, OrderSide.SELL, 0.0001),
            OrderSide.SELL,
        )
        self.assertIsNone(daily_prediction(100.005, 100.0, None, 0.0001))

    def test_threshold_boundaries_do_not_change_prediction(self) -> None:
        positive_threshold = (100.01 - 100.0) / 100.0
        negative_threshold = abs((99.99 - 100.0) / 100.0)
        self.assertEqual(
            daily_prediction(100.01, 100.0, OrderSide.SELL, positive_threshold),
            OrderSide.SELL,
        )
        self.assertEqual(
            daily_prediction(99.99, 100.0, OrderSide.BUY, negative_threshold),
            OrderSide.BUY,
        )


class ConfigTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = TrumpBollingerEmaCandlestickStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertTrue(config.filter_fractals)
        self.assertEqual(config.threshold, 0.0001)
        self.assertEqual(config.trade_size, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = TrumpBollingerEmaCandlestickStrategyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 2)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "TrumpBollingerEmaCandlestickStrategy",
                "TrumpBollingerEmaCandlestickStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(TrumpBollingerEmaCandlestickStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(TrumpBollingerEmaCandlestickStrategy, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("trump_bollinger_ema_candlestick_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, TrumpBollingerEmaCandlestickStrategyConfig)
        self.assertIs(descriptor.strategy_cls, TrumpBollingerEmaCandlestickStrategy)


if __name__ == "__main__":
    unittest.main()
