from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_v_pattern_misu_cf697 import __all__
from strategies.tv_v_pattern_misu_cf697.strategy import (
    TvVPatternMisuCf697Config,
    TvVPatternMisuCf697Strategy,
    VPatternSignalEngine,
    crossover,
)


class VPatternLogicTest(unittest.TestCase):
    def test_crossover_requires_prior_bar_below_level(self) -> None:
        self.assertTrue(crossover(98.0, 101.0, 100.0, 100.0))
        self.assertFalse(crossover(101.0, 102.0, 100.0, 100.0))

    def test_engine_accepts_default_pine_parameters(self) -> None:
        engine = VPatternSignalEngine()
        for open_, high, low, close in (
            (100.0, 101.0, 99.0, 100.5),
            (100.5, 102.0, 100.0, 101.5),
            (101.5, 103.0, 101.0, 102.5),
        ):
            engine.update(open_=open_, high=high, low=low, close=close)
        self.assertGreater(engine.pivots.mid_p, 0.0)


class PackageContractTest(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertEqual(
            __all__,
            ["TvVPatternMisuCf697Config", "TvVPatternMisuCf697Strategy"],
        )

    def test_defaults_match_pine(self) -> None:
        config = TvVPatternMisuCf697Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        self.assertEqual(config.deviation_mult, 3.1)
        self.assertEqual(config.pivot_depth, 8)
        self.assertEqual(config.max_bars_valid, 11)

    def test_config_matches_manifest_preset(self) -> None:
        preset = json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs" / "default.json"
            ).read_text(encoding="utf-8"),
        )["strategy"]
        config = TvVPatternMisuCf697Config(
            instrument_id=InstrumentId.from_str(preset["instrument_id"]),
            bar_type=BarType.from_str(preset["bar_type"]),
            deviation_mult=preset["deviation_mult"],
            pivot_depth=preset["pivot_depth"],
        )
        self.assertEqual(float(config.deviation_mult), 3.1)
        self.assertIsInstance(TvVPatternMisuCf697Strategy(config), TvVPatternMisuCf697Strategy)
