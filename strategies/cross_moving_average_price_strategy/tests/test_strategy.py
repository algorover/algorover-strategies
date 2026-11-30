from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cross_moving_average_price_strategy.strategy import CrossMovingAveragePriceStrategyConfig
from strategies.cross_moving_average_price_strategy.strategy import _MovingAverageState
from strategies.cross_moving_average_price_strategy.strategy import next_trend
from strategies.cross_moving_average_price_strategy.strategy import reversal_direction


class CrossMovingAveragePriceStrategyTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = CrossMovingAveragePriceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            enable_long=True,
            enable_short=True,
            order_fraction=0.1,
            ma_type="SMA",
            ma_source="close",
            ma_length=30,
            ma_offset=0,
            anti_saw=True,
            from_year=1900,
            to_year=2100,
            from_month=1,
            to_month=12,
            from_day=1,
            to_day=31,
            warmup_days=30,
        )

        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.ma_length, 30)
        self.assertEqual(config.ma_offset, 0)
        self.assertTrue(config.anti_saw)

    def test_anti_saw_trend_persists_until_entire_bar_clears_average(self) -> None:
        self.assertEqual(next_trend(-1, close=11, high=12, low=10.1, ma=10, anti_saw=True), 1)
        self.assertEqual(next_trend(1, close=9, high=9.9, low=8, ma=10, anti_saw=True), -1)
        self.assertEqual(next_trend(1, close=9, high=11, low=8, ma=10, anti_saw=True), 1)
        self.assertEqual(next_trend(-1, close=11, high=12, low=9, ma=10, anti_saw=True), -1)

    def test_non_anti_saw_mode_uses_close(self) -> None:
        self.assertEqual(next_trend(-1, close=10.1, high=12, low=8, ma=10, anti_saw=False), 1)
        self.assertEqual(next_trend(1, close=9.9, high=12, low=8, ma=10, anti_saw=False), -1)
        self.assertEqual(next_trend(-1, close=10, high=12, low=8, ma=10, anti_saw=False), -1)

    def test_only_full_reversals_create_signals(self) -> None:
        self.assertEqual(reversal_direction(-1, 1), 1)
        self.assertEqual(reversal_direction(1, -1), -1)
        self.assertEqual(reversal_direction(0, 1), 0)
        self.assertEqual(reversal_direction(1, 1), 0)

    def test_sma_warmup_and_offset(self) -> None:
        average = _MovingAverageState(period=3, ma_type="SMA", offset=1)
        outputs = [average.update(value, value, 1.0) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(outputs, [None, None, None, 2.0])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = CrossMovingAveragePriceStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )

        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])
        self.assertIn(config.ma_type, {"SMA", "EMA", "VWMA", "DEMA", "TEMA", "KAMA", "PCMA"})
        self.assertGreaterEqual(config.warmup_days, config.ma_length + config.ma_offset)


if __name__ == "__main__":
    unittest.main()
