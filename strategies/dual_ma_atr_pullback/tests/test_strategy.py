from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_atr_pullback.strategy import DualMaAtrPullbackConfig
from strategies.dual_ma_atr_pullback.strategy import entry_direction
from strategies.dual_ma_atr_pullback.strategy import protective_prices
from strategies.dual_ma_atr_pullback.strategy import pullback_states
from strategies.dual_ma_atr_pullback.strategy import true_range


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


class DualMaAtrPullbackTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMaAtrPullbackConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            fast_ema_period=10,
            slow_ema_period=50,
            atr_period=14,
            stop_loss_multiplier=2.0,
            order_fraction=1.0,
            warmup_days=5,
        )
        self.assertEqual(config.fast_ema_period, 10)
        self.assertEqual(config.slow_ema_period, 50)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.stop_loss_multiplier, 2.0)

    def test_long_signal_requires_previous_pullback_and_current_recovery(self) -> None:
        pullback, rally = pullback_states(
            high=102.0,
            low=96.0,
            close=99.0,
            fast_ema=100.0,
            slow_ema=95.0,
        )
        self.assertTrue(pullback)
        self.assertFalse(rally)
        self.assertEqual(
            entry_direction(
                open_price=99.0,
                close=102.0,
                fast_ema=100.0,
                slow_ema=95.0,
                previous_pullback=pullback,
                previous_rally=rally,
            ),
            "LONG",
        )

    def test_short_signal_is_symmetric(self) -> None:
        pullback, rally = pullback_states(
            high=104.0,
            low=98.0,
            close=101.0,
            fast_ema=100.0,
            slow_ema=105.0,
        )
        self.assertFalse(pullback)
        self.assertTrue(rally)
        self.assertEqual(
            entry_direction(
                open_price=101.0,
                close=98.0,
                fast_ema=100.0,
                slow_ema=105.0,
                previous_pullback=pullback,
                previous_rally=rally,
            ),
            "SHORT",
        )

    def test_atr_range_and_protective_prices_match_source_formulas(self) -> None:
        self.assertEqual(true_range(high=108.0, low=103.0, previous_close=100.0), 8.0)
        self.assertEqual(
            protective_prices(
                entry_price=100.0,
                atr=3.0,
                stop_loss_multiplier=2.0,
                is_long=True,
            ),
            (94.0, 112.0),
        )
        self.assertEqual(
            protective_prices(
                entry_price=100.0,
                atr=3.0,
                stop_loss_multiplier=2.0,
                is_long=False,
            ),
            (106.0, 88.0),
        )

    def test_invalid_period_order_and_short_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            from strategies.dual_ma_atr_pullback.strategy import DualMaAtrPullback

            DualMaAtrPullback(
                DualMaAtrPullbackConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    fast_ema_period=50,
                    slow_ema_period=50,
                ),
            )
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            DualMaAtrPullback(
                DualMaAtrPullbackConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    warmup_days=4,
                ),
            )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DualMaAtrPullbackConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_marketplace_manifest_keeps_slug_and_semver(self) -> None:
        path = Path(__file__).resolve().parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "dual-ma-atr-pullback")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
