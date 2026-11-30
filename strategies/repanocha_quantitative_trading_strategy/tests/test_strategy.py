import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.repanocha_quantitative_trading_strategy import (
    RepanochaQuantitativeTradingStrategy,
    RepanochaQuantitativeTradingStrategyConfig,
)
from strategies.repanocha_quantitative_trading_strategy.strategy import _SignalEngine, trailing_offset_pct


class RepanochaQuantitativeTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RepanochaQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            t3_length=3,
            t3_factor=0.4,
            range_period=23,
            range_multiplier=1.5,
            adx_length=12,
            adx_threshold=8.0,
            sar_start=0.07,
            sar_increment=0.05,
            sar_maximum=0.15,
            rsi_length=14,
            rsi_center_line=52.0,
            macd_fast_length=10,
            macd_slow_length=19,
            macd_signal_length=9,
            trailing_activation_pct=0.5,
            trailing_low_profit_offset_pct=0.25,
            trailing_high_profit_offset_pct=1.0,
            anti_liquidation_activation_pct=2.0,
            stop_loss_enabled=False,
            stop_loss_pct=3.0,
            ticks_correction=2.0,
        )
        strategy = RepanochaQuantitativeTradingStrategy(config)
        self.assertTrue(strategy.config.allow_long)
        self.assertTrue(strategy.config.allow_short)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = RepanochaQuantitativeTradingStrategyConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        RepanochaQuantitativeTradingStrategy(config)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertGreaterEqual(config.warmup_days, config.minimum_signal_bars)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)

    def test_dynamic_trailing_offset_matches_source_points(self) -> None:
        self.assertAlmostEqual(trailing_offset_pct(0.5, 0.25, 1.0), 0.25)
        self.assertAlmostEqual(trailing_offset_pct(10.0, 0.25, 1.0), 1.0)
        self.assertAlmostEqual(trailing_offset_pct(0.0, 0.25, 1.0), 0.25)

    def test_signal_direction_follows_monotonic_trends(self) -> None:
        config = RepanochaQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            minimum_signal_bars=2,
            range_multiplier=0.1,
        )
        rising = _SignalEngine(config)
        rising_results = [rising.update(101 + i, 99 + i, 100 + i) for i in range(80)]
        falling = _SignalEngine(config)
        falling_results = [falling.update(201 - i, 199 - i, 200 - i) for i in range(80)]
        self.assertTrue(any(result and result.long_entry for result in rising_results))
        self.assertFalse(any(result and result.short_entry for result in rising_results))
        self.assertTrue(any(result and result.short_entry for result in falling_results))
        self.assertFalse(any(result and result.long_entry for result in falling_results))


if __name__ == "__main__":
    unittest.main()
