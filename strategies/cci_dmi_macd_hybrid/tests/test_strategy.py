from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cci_dmi_macd_hybrid import CciDmiMacdHybrid
from strategies.cci_dmi_macd_hybrid import CciDmiMacdHybridConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CciDmiMacdHybridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = CciDmiMacdHybrid(self.config)

    def test_config_preserves_fmz_defaults(self) -> None:
        self.assertEqual(self.config.cci_period, 14)
        self.assertEqual(self.config.overbought_level, 100.0)
        self.assertEqual(self.config.oversold_level, -100.0)
        self.assertEqual(self.config.macd_fast_period, 24)
        self.assertEqual(self.config.macd_slow_period, 52)
        self.assertEqual(self.config.macd_signal_period, 9)

    def test_ema_uses_pine_alpha(self) -> None:
        self.assertEqual(self.strategy._ema(None, 10.0, 9), 10.0)
        self.assertAlmostEqual(self.strategy._ema(10.0, 20.0, 9), 12.0)

    def test_signal_conditions_preserve_direction_and_exits(self) -> None:
        self.strategy._previous_cci = -110.0
        self.strategy._update_cci = lambda bar: -90.0
        self.strategy._update_dmi = lambda bar: (25.0, 10.0)
        self.strategy._update_macd = lambda close: (2.0, 1.0)
        result = self.strategy._advance(_BarStub(100.0))
        self.assertEqual(result, (True, False, False, False))

        self.strategy._previous_cci = 110.0
        self.strategy._update_cci = lambda bar: 90.0
        self.strategy._update_dmi = lambda bar: (10.0, 25.0)
        self.strategy._update_macd = lambda close: (-2.0, -1.0)
        result = self.strategy._advance(_BarStub(100.0))
        self.assertEqual(result, (False, True, False, False))

    def test_default_files_keep_requested_version(self) -> None:
        package = Path(__file__).parents[1]
        defaults = json.loads((package / "configs/default.json").read_text())
        self.assertEqual(defaults["strategy"]["quantity"], 1.0)


class _PriceStub:
    def __init__(self, value: float) -> None:
        self.value = value

    def as_double(self) -> float:
        return self.value


class _BarStub:
    def __init__(self, close: float) -> None:
        self.close = _PriceStub(close)


if __name__ == "__main__":
    unittest.main()
