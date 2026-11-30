from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.vwma_adx_momentum_trend_long import VwmaAdxMomentumTrendLong
from strategies.vwma_adx_momentum_trend_long import VwmaAdxMomentumTrendLongConfig
from strategies.vwma_adx_momentum_trend_long.strategy import LinearPercentileWindow
from strategies.vwma_adx_momentum_trend_long.strategy import PineCustomDmi
from strategies.vwma_adx_momentum_trend_long.strategy import SignalEngine
from strategies.vwma_adx_momentum_trend_long.strategy import VwmaWindow


class IndicatorTest(unittest.TestCase):
    def test_vwma_uses_bar_volume_weights(self) -> None:
        indicator = VwmaWindow(3)
        self.assertIsNone(indicator.update(10.0, 1.0))
        self.assertIsNone(indicator.update(20.0, 2.0))
        self.assertAlmostEqual(indicator.update(30.0, 3.0), 140.0 / 6.0)

    def test_percentile_uses_linear_interpolation(self) -> None:
        indicator = LinearPercentileWindow(5)
        for value in [1.0, 2.0, 3.0, 4.0]:
            self.assertIsNone(indicator.update(value, 15.0))
        self.assertAlmostEqual(indicator.update(5.0, 15.0), 1.6)

    def test_custom_dmi_preserves_source_offsets(self) -> None:
        indicator = PineCustomDmi(dmi_period=2, adx_period=2)
        result = None
        for index in range(5):
            result = indicator.update(11.0 + index, 9.0 + index, 10.0 + index, 100.0)
        self.assertIsNotNone(result)
        adx, plus, minus = result  # type: ignore[misc]
        self.assertGreater(adx, 0.0)
        self.assertGreater(plus, 11.0)
        self.assertEqual(minus, -11.0)


class SignalEngineTest(unittest.TestCase):
    @staticmethod
    def create_engine() -> SignalEngine:
        return SignalEngine(
            fast_vwma_period=2,
            slow_vwma_period=3,
            channel_period=2,
            channel_high_weight=0.1,
            channel_factor=0.995,
            dmi_period=2,
            adx_period=2,
            adx_threshold=0.1,
            dmi_spread_threshold=0.1,
            volume_percentile_period=3,
            volume_lower_percentile=15.0,
            volume_upper_percentile=95.0,
            channel_slope_min_pct=-100.0,
            roc_period=1,
            roc_min_pct=-100.0,
        )

    def test_previous_high_is_exposed_as_stop_source(self) -> None:
        engine = self.create_engine()
        engine.update(10.0, 12.0, 9.0, 11.0, 100.0)
        snapshot = engine.update(11.0, 13.0, 10.0, 12.0, 100.0)
        self.assertEqual(snapshot.stop_source, 12.0)

    def test_falling_cross_never_emits_short_entry(self) -> None:
        engine = self.create_engine()
        emitted = []
        for index, close in enumerate([10.0, 11.0, 12.0, 11.0, 9.0, 8.0]):
            snapshot = engine.update(close - 0.2, close + 1.0, close - 1.0, close, 100.0 + index)
            emitted.append(snapshot.enter_long)
        self.assertFalse(any(emitted))


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = VwmaAdxMomentumTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_vwma_period, 9)
        self.assertEqual(config.slow_vwma_period, 14)
        self.assertEqual(config.channel_period, 89)
        self.assertEqual(config.dmi_period, 7)
        self.assertEqual(config.adx_period, 10)
        self.assertEqual(config.volume_percentile_period, 60)
        self.assertEqual(config.stop_multiplier, 0.98)
        self.assertEqual(config.max_holding_bars, 66)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = VwmaAdxMomentumTrendLongConfig(**values)
        self.assertLess(config.fast_vwma_period, config.slow_vwma_period)
        self.assertLess(config.volume_lower_percentile, config.volume_upper_percentile)
        self.assertGreaterEqual(config.warmup_days * 24, config.channel_period * 2 - 1)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            VwmaAdxMomentumTrendLong(
                VwmaAdxMomentumTrendLongConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
                )
            )


if __name__ == "__main__":
    unittest.main()
