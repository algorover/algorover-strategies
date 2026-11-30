import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_intraday_scalping import EmaIntradayScalpingStrategy
from strategies.ema_intraday_scalping import EmaIntradayScalpingStrategyConfig
from strategies.ema_intraday_scalping.strategy import _crossover_signal
from strategies.ema_intraday_scalping.strategy import _stop_price
from strategies.ema_intraday_scalping.strategy import _WilderAtr


class EmaIntradayScalpingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = EmaIntradayScalpingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=9,
            slow_ema_length=15,
            atr_length=14,
            atr_multiplier=1.5,
        )

        strategy = EmaIntradayScalpingStrategy(config)

        self.assertEqual(strategy.config.fast_ema_length, 9)
        self.assertEqual(strategy.config.slow_ema_length, 15)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.atr_multiplier, 1.5)

    def test_signal_preserves_close_cross_and_candle_filters(self) -> None:
        self.assertEqual(_crossover_signal(99, 100, 102, 101, 101, 100), 1)
        self.assertEqual(_crossover_signal(101, 100, 98, 99, 99, 100), -1)
        self.assertEqual(_crossover_signal(99, 100, 102, 103, 101, 100), 0)
        self.assertEqual(_crossover_signal(101, 100, 98, 97, 99, 100), 0)
        self.assertEqual(_crossover_signal(99, 100, 102, 101, 101, 102), 0)

    def test_atr_uses_true_range_seed_and_wilder_smoothing(self) -> None:
        atr = _WilderAtr(3)

        self.assertEqual(atr.update(11, 9, 10), 0.0)
        self.assertEqual(atr.update(13, 10, 12), 0.0)
        self.assertAlmostEqual(atr.update(15, 11, 14), 3.0)
        self.assertAlmostEqual(atr.update(16, 13, 15), 3.0)
        self.assertTrue(atr.initialized)

    def test_stop_levels_preserve_fmz_direction(self) -> None:
        self.assertEqual(_stop_price(1, 100.0, 4.0, 1.5), 94.0)
        self.assertEqual(_stop_price(-1, 100.0, 4.0, 1.5), 106.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EmaIntradayScalpingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ema_length=strategy_data["fast_ema_length"],
            slow_ema_length=strategy_data["slow_ema_length"],
            atr_length=strategy_data["atr_length"],
            atr_multiplier=strategy_data["atr_multiplier"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_length)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("ema_intraday_scalping", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, EmaIntradayScalpingStrategy)
        self.assertIs(descriptor.config_cls, EmaIntradayScalpingStrategyConfig)

    def test_invalid_period_order_is_rejected(self) -> None:
        config = EmaIntradayScalpingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=15,
            slow_ema_length=9,
        )

        with self.assertRaisesRegex(ValueError, "fast_ema_length"):
            EmaIntradayScalpingStrategy(config)


if __name__ == "__main__":
    unittest.main()
