from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy

from strategies.trading_abc.strategy import TradingABC
from strategies.trading_abc.strategy import TradingABCConfig
from strategies.trading_abc.strategy import _SignalEngine


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config() -> TradingABCConfig:
    """Build the immutable FMZ defaults independently from the recommended preset."""
    return TradingABCConfig(
        instrument_id="BTCUSDT-PERP.BINANCE",
        bar_type="BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
        zigzag_period=8,
        fibonacci_max=0.618,
        fibonacci_min=0.382,
        error_rate_percent=5.0,
        sma_1_length=50,
        sma_2_length=100,
        sma_3_length=150,
        sma_4_length=200,
        ema_1_length=20,
        ema_2_length=40,
    )


class TradingABCTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("trading_abc", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, TradingABC)
        self.assertIs(descriptor.config_cls, TradingABCConfig)

    def test_source_defaults_are_constructible(self) -> None:
        config = source_default_config()

        self.assertEqual(config.zigzag_period, 8)
        self.assertEqual(config.fibonacci_max, 0.618)
        self.assertEqual(config.fibonacci_min, 0.382)
        self.assertEqual(config.error_rate_percent, 5.0)
        self.assertEqual(
            (config.sma_1_length, config.sma_2_length, config.sma_3_length, config.sma_4_length),
            (50, 100, 150, 200),
        )
        self.assertEqual((config.ema_1_length, config.ema_2_length), (20, 40))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(TradingABCConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertFalse(payload["backtest"]["download"])

    def test_zigzag_tracks_extensions_and_direction_changes(self) -> None:
        engine = _SignalEngine(source_default_config())
        changed = []
        for high, low in ((10.0, 8.0), (11.0, 9.0), (12.0, 10.0), (11.0, 7.0)):
            engine.highs.append(high)
            engine.lows.append(low)
            engine.closes.append((high + low) / 2.0)
            changed.append(engine._update_zigzag(high, low)[0])

        self.assertEqual(changed, [True, True, True, True])
        self.assertEqual(engine.direction, -1)
        self.assertEqual([point[0] for point in engine.zigzag[:2]], [7.0, 12.0])

    def test_fibonacci_tolerance_uses_source_percentage_units(self) -> None:
        config = source_default_config()
        error = config.error_rate_percent / 100.0

        self.assertAlmostEqual(config.fibonacci_min * (1.0 - error), 0.3629)
        self.assertAlmostEqual(config.fibonacci_max * (1.0 + error), 0.6489)

    def test_bounce_signals_preserve_long_and_short_direction(self) -> None:
        long_engine = _SignalEngine(source_default_config())
        long_engine.trend = 1
        long_engine.previous_upper = 1
        long_engine.previous_lower = 1
        long_engine.last_zigzag_point = 90.0
        long_engine.abc_lows = [95.0]
        long_engine.abc_highs = [105.0]
        with patch.object(long_engine, "_moving_averages", return_value=[100.0]), patch.object(
            long_engine,
            "_update_zigzag",
            return_value=(False, False, False),
        ):
            long_state = long_engine.update(99.0, 102.0, 98.0, 101.0)

        short_engine = _SignalEngine(source_default_config())
        short_engine.trend = -1
        short_engine.previous_upper = 1
        short_engine.previous_lower = 1
        short_engine.last_zigzag_point = 110.0
        short_engine.abc_lows = [95.0]
        short_engine.abc_highs = [105.0]
        with patch.object(short_engine, "_moving_averages", return_value=[100.0]), patch.object(
            short_engine,
            "_update_zigzag",
            return_value=(False, False, False),
        ):
            short_state = short_engine.update(101.0, 102.0, 98.0, 99.0)

        self.assertEqual((long_state.long_signal, long_state.short_signal), (True, False))
        self.assertEqual((short_state.long_signal, short_state.short_signal), (False, True))

    def test_package_exports_exactly_two_concrete_classes(self) -> None:
        import strategies.trading_abc as package

        self.assertEqual(package.__all__, ["TradingABC", "TradingABCConfig"])
        self.assertIs(package.TradingABC, TradingABC)
        self.assertIs(package.TradingABCConfig, TradingABCConfig)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


if __name__ == "__main__":
    unittest.main()
