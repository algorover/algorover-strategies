from __future__ import annotations

import json
import unittest
from pathlib import Path

from strategies.dmi_rsi_trend_following.strategy import DmiRsiTrendFollowingConfig
from strategies.dmi_rsi_trend_following.strategy import SourceDmi
from strategies.dmi_rsi_trend_following.strategy import source_signal
from strategies.dmi_rsi_trend_following.strategy import source_stop_price


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_source_numeric_defaults(self) -> None:
        config = DmiRsiTrendFollowingConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            adx_smoothing=14,
            di_length=14,
            trailing_stop_loss_factor=0.5,
            rsi_length=14,
            rsi_overbought=70,
            rsi_oversold=30,
            adx_threshold=20,
        )
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.trailing_stop_loss_factor, 0.5)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70)
        self.assertEqual(config.rsi_oversold, 30)
        self.assertEqual(config.adx_threshold, 20)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = DmiRsiTrendFollowingConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.bar_type), market["bar_type"])
        self.assertTrue(str(strategy.bar_type).startswith(f"{strategy.instrument_id}-"))
        self.assertGreater(strategy.rsi_overbought, strategy.rsi_oversold)
        self.assertGreaterEqual(strategy.warmup_days * 24, 28)


class SourceSignalTest(unittest.TestCase):
    def test_oversold_with_negative_di_dominance_opens_long(self) -> None:
        self.assertEqual(
            source_signal(
                rsi=29.9,
                adx=20.1,
                plus_di=12.0,
                minus_di=18.0,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
                adx_threshold=20.0,
            ),
            1,
        )

    def test_overbought_with_positive_di_dominance_opens_short(self) -> None:
        self.assertEqual(
            source_signal(
                rsi=70.1,
                adx=20.1,
                plus_di=18.0,
                minus_di=12.0,
                rsi_overbought=70.0,
                rsi_oversold=30.0,
                adx_threshold=20.0,
            ),
            -1,
        )

    def test_source_thresholds_are_strict(self) -> None:
        for rsi, adx in ((30.0, 21.0), (29.0, 20.0)):
            self.assertEqual(
                source_signal(
                    rsi=rsi,
                    adx=adx,
                    plus_di=10.0,
                    minus_di=20.0,
                    rsi_overbought=70.0,
                    rsi_oversold=30.0,
                    adx_threshold=20.0,
                ),
                0,
            )


class SourceIndicatorAndStopTest(unittest.TestCase):
    def test_dmi_requires_both_wilder_warmups(self) -> None:
        dmi = SourceDmi(di_length=14, adx_smoothing=14)
        for index in range(27):
            price = 100.0 + index
            dmi.update(price + 1.0, price - 1.0, price)
            self.assertFalse(dmi.initialized)
        dmi.update(128.0, 126.0, 127.0)
        self.assertTrue(dmi.initialized)
        self.assertAlmostEqual(dmi.adx or 0.0, 100.0)
        self.assertGreater(dmi.plus or 0.0, dmi.minus or 0.0)

    def test_fixed_stop_prices_match_source_percentage(self) -> None:
        self.assertEqual(
            source_stop_price(side=1, average_entry=100.0, trailing_stop_loss_factor=0.5),
            99.5,
        )
        self.assertEqual(
            source_stop_price(side=-1, average_entry=100.0, trailing_stop_loss_factor=0.5),
            100.49999999999999,
        )


if __name__ == "__main__":
    unittest.main()
