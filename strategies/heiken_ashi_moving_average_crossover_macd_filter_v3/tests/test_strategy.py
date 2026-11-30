import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.heiken_ashi_moving_average_crossover_macd_filter_v3 import (
    HeikenAshiMovingAverageCrossoverMacdFilterV3,
    HeikenAshiMovingAverageCrossoverMacdFilterV3Config,
)
from strategies.heiken_ashi_moving_average_crossover_macd_filter_v3.strategy import SignalState


def _bar(index: int, close: float) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
    ts = index * 15 * 60 * 1_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1.0:.1f}"),
        high=Price.from_str(f"{close + 2.0:.1f}"),
        low=Price.from_str(f"{close - 2.0:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = HeikenAshiMovingAverageCrossoverMacdFilterV3Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            candle_timeframe_minutes=60,
            candle_shift=1,
            ema_timeframe_minutes=180,
            ema_timeframe_shift=0,
            fast_ma_length=1,
            fast_ma_shift=1,
            slow_ma_length=30,
            slow_ma_shift=1,
            macd_filter=False,
            macd_timeframe_minutes=15,
            macd_shift=1,
        )
        HeikenAshiMovingAverageCrossoverMacdFilterV3(config)

    def test_signal_direction_preserves_cross_and_macd_gate(self):
        upward = SignalState(11.0, 10.0, 9.0, 10.0, -1.0, 0.0)
        downward = SignalState(9.0, 10.0, 11.0, 10.0, 1.0, 0.0)
        self.assertEqual(upward.direction(False), 1)
        self.assertEqual(upward.direction(True), 0)
        self.assertEqual(downward.direction(False), -1)
        self.assertEqual(downward.direction(True), 0)

    def test_multitimeframe_state_warms(self):
        config = HeikenAshiMovingAverageCrossoverMacdFilterV3Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = HeikenAshiMovingAverageCrossoverMacdFilterV3(config)
        state = None
        for index in range(1, 801):
            candidate = strategy._advance(_bar(index, 50000.0 + index))
            state = candidate or state
        self.assertIsNotNone(state)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = HeikenAshiMovingAverageCrossoverMacdFilterV3Config(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        HeikenAshiMovingAverageCrossoverMacdFilterV3(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
