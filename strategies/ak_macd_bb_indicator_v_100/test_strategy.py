from __future__ import annotations

import importlib
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.ak_macd_bb_indicator_v_100.strategy import AkMacdBbIndicatorV100Config
from strategies.ak_macd_bb_indicator_v_100.strategy import _MacdBollingerSignal
from strategies.ak_macd_bb_indicator_v_100.strategy import _is_45_minute_close


class MacdBollingerSignalTest(unittest.TestCase):
    def test_five_minute_bars_follow_45_minute_boundaries(self) -> None:
        minute = 60_000_000_000

        self.assertTrue(_is_45_minute_close(45 * minute))
        self.assertTrue(_is_45_minute_close(90 * minute))
        self.assertFalse(_is_45_minute_close(40 * minute))
        self.assertFalse(_is_45_minute_close(85 * minute))

    def test_constant_prices_remain_neutral(self) -> None:
        signal = _MacdBollingerSignal(3, 1.0, 2, 4)

        directions = [signal.update(100.0) for _ in range(8)]

        self.assertEqual(directions, [0] * 8)
        self.assertTrue(signal.initialized)
        self.assertEqual(signal.macd, 0.0)

    def test_breakouts_keep_fmz_direction(self) -> None:
        signal = _MacdBollingerSignal(3, 1.0, 2, 4)

        upward = [signal.update(close) for close in [100.0, 100.0, 100.0, 120.0]]
        downward = [signal.update(close) for close in [120.0, 120.0, 80.0]]

        self.assertEqual(upward[-1], 1)
        self.assertEqual(downward[-1], -1)

    def test_reset_clears_all_rolling_state(self) -> None:
        signal = _MacdBollingerSignal(2, 1.0, 2, 3)
        signal.update(100.0)
        signal.update(120.0)

        signal.reset()

        self.assertFalse(signal.initialized)
        self.assertIsNone(signal.fast_ema)
        self.assertIsNone(signal.slow_ema)
        self.assertEqual(list(signal.macd_values), [])


class StrategyPackageTest(unittest.TestCase):
    def test_config_preserves_fmz_defaults(self) -> None:
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        config = AkMacdBbIndicatorV100Config(
            instrument_id=instrument_id,
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.bb_period, 10)
        self.assertEqual(config.deviation, 1.0)
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = importlib.import_module("strategies.ak_macd_bb_indicator_v_100")
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)


if __name__ == "__main__":
    unittest.main()
