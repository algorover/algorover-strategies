from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_heikin_ashi_supertrend_2fb7 import (
    TvHeikinAshiSupertrend2fb7,
    TvHeikinAshiSupertrend2fb7Config,
)
from strategies.tv_heikin_ashi_supertrend_2fb7.signal_engine import HaSupertrendSignal

PACKAGE = Path(__file__).resolve().parents[1]


class HaSupertrendSignalTest(unittest.TestCase):
    def test_emits_bars_after_atr_warmup(self) -> None:
        signal = HaSupertrendSignal(atr_period=3, atr_multiplier=2.0)
        price = 100.0
        outputs = []
        for i in range(20):
            o, h, l, c = price, price + 2.0, price - 2.0, price + (0.5 if i % 2 == 0 else -0.5)
            price = c
            bar = signal.update(o, h, l, c)
            if bar is not None:
                outputs.append(bar)
        self.assertGreaterEqual(len(outputs), 5)
        self.assertTrue(all(abs(b.direction) == 1 for b in outputs))


class PackageContractTest(unittest.TestCase):
    def test_defaults_match_source(self) -> None:
        config = TvHeikinAshiSupertrend2fb7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        self.assertEqual(config.supertrend_atr_period, 10)
        self.assertAlmostEqual(config.supertrend_atr_multiplier, 2.7)
        self.assertAlmostEqual(config.profit_target_percent, 47.0)

    def test_exports(self) -> None:
        import strategies.tv_heikin_ashi_supertrend_2fb7 as package

        exports = [getattr(package, name) for name in package.__all__]
        configs = [v for v in exports if isinstance(v, type) and issubclass(v, StrategyConfig)]
        strategies = [v for v in exports if isinstance(v, type) and issubclass(v, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_preset_keys_in_manifest_parameters(self) -> None:
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        defs = {item["name"] for item in manifest["parameter_definitions"]}
        self.assertEqual(defs, set(preset["strategy"]))


if __name__ == "__main__":
    unittest.main()
