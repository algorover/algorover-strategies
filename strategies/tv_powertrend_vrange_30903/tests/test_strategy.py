from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_powertrend_vrange_30903 import __all__
from strategies.tv_powertrend_vrange_30903.strategy import (
    TvPowertrendVrange30903Config,
    TvPowertrendVrange30903Strategy,
    rngfilt_volumeadj,
    source_signals,
    smoothrng_value,
    trend_up_streak,
)


class PowertrendLogicTest(unittest.TestCase):
    def test_trend_up_streak_resets_on_decline(self) -> None:
        streak = trend_up_streak(3.0, 102.0, 101.0)
        self.assertEqual(streak, 4.0)
        streak = trend_up_streak(streak, 101.5, 102.0)
        self.assertEqual(streak, 0.0)

    def test_volume_rngfilt_prefers_previous_when_volume_falls(self) -> None:
        filt = rngfilt_volumeadj(100.0, 10.0, 12.0, 2.0, 99.0)
        self.assertEqual(filt, 99.0)

    def test_entry_requires_upward_streak_and_hband_cross(self) -> None:
        entry, exit_sig = source_signals(
            close=105.0,
            prev_close=100.0,
            hband=104.0,
            prev_hband=103.0,
            lowband=96.0,
            prev_lowband=96.0,
            trend_streak=2.0,
        )
        self.assertTrue(entry)
        self.assertFalse(exit_sig)

    def test_smoothrng_needs_warmup(self) -> None:
        _, _, smrng = smoothrng_value(None, 100.0, None, None, sampling_period=5, range_mult=3.0)
        self.assertIsNone(smrng)


class PackageContractTest(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertEqual(
            __all__,
            ["TvPowertrendVrange30903Config", "TvPowertrendVrange30903Strategy"],
        )

    def test_defaults_match_pine(self) -> None:
        config = TvPowertrendVrange30903Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        self.assertEqual(config.sampling_period, 200)
        self.assertEqual(config.range_multiplier, 3.0)

    def test_config_matches_manifest_preset(self) -> None:
        preset = json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs" / "default.json"
            ).read_text(encoding="utf-8"),
        )["strategy"]
        config = TvPowertrendVrange30903Config(
            instrument_id=InstrumentId.from_str(preset["instrument_id"]),
            bar_type=BarType.from_str(preset["bar_type"]),
            sampling_period=preset["sampling_period"],
            range_multiplier=preset["range_multiplier"],
            order_fraction=preset["order_fraction"],
        )
        self.assertEqual(float(config.order_fraction), 0.1)
        self.assertIsInstance(TvPowertrendVrange30903Strategy(config), TvPowertrendVrange30903Strategy)
