from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.indicator_wave_trend_oscillator.strategy import IndicatorWaveTrendOscillator
from strategies.indicator_wave_trend_oscillator.strategy import IndicatorWaveTrendOscillatorConfig
from strategies.indicator_wave_trend_oscillator.strategy import ema_next
from strategies.indicator_wave_trend_oscillator.strategy import threshold_signal
from strategies.indicator_wave_trend_oscillator.strategy import update_wave_trend


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class WaveTrendTests(unittest.TestCase):
    def test_ema_seeds_and_blends(self) -> None:
        self.assertEqual(ema_next(None, 10.0, 3), 10.0)
        self.assertEqual(ema_next(10.0, 16.0, 3), 13.0)

    def test_wave_trend_uses_hlc3_and_cascaded_emas(self) -> None:
        first = update_wave_trend(
            None,
            high=12.0,
            low=9.0,
            close=9.0,
            channel_length=3,
            average_length=2,
        )
        self.assertEqual(first.esa, 10.0)
        self.assertEqual(first.deviation, 0.0)
        self.assertIsNone(first.wt1)

        second = update_wave_trend(
            first,
            high=15.0,
            low=12.0,
            close=12.0,
            channel_length=3,
            average_length=2,
        )
        self.assertEqual(second.esa, 11.5)
        self.assertEqual(second.deviation, 0.75)
        self.assertAlmostEqual(second.wt1 or 0.0, 133.33333333333334)

    def test_signal_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(threshold_signal(60.1, 60.0, -60.0), OrderSide.SELL)
        self.assertEqual(threshold_signal(-60.1, 60.0, -60.0), OrderSide.BUY)
        self.assertIsNone(threshold_signal(60.0, 60.0, -60.0))
        self.assertIsNone(threshold_signal(-60.0, 60.0, -60.0))
        self.assertIsNone(threshold_signal(0.0, 60.0, -60.0))

    def test_config_preserves_source_defaults(self) -> None:
        config = IndicatorWaveTrendOscillatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.channel_length, 10)
        self.assertEqual(config.average_length, 21)
        self.assertEqual(config.overbought_level_1, 60.0)
        self.assertEqual(config.overbought_level_2, 53.0)
        self.assertEqual(config.oversold_level_1, -60.0)
        self.assertEqual(config.oversold_level_2, -53.0)

    def test_source_backtest_overbought_override_is_representable(self) -> None:
        config = IndicatorWaveTrendOscillatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            overbought_level_1=40.0,
        )
        strategy = IndicatorWaveTrendOscillator(config)
        self.assertEqual(strategy.config.overbought_level_1, 40.0)

    def test_package_metadata_and_discovery(self) -> None:
        default_config = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(default_config["strategy"]["channel_length"], 10)
        self.assertTrue(marketplace["version"])
        descriptor = resolve_strategy(
            "indicator_wave_trend_oscillator",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, IndicatorWaveTrendOscillator)
        self.assertIs(descriptor.config_cls, IndicatorWaveTrendOscillatorConfig)


if __name__ == "__main__":
    unittest.main()
