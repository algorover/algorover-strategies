import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_moving_average_trend_following import (
    DoubleMovingAverageTrendFollowing,
    DoubleMovingAverageTrendFollowingConfig,
)


class DoubleMovingAverageTrendFollowingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")

    def _strategy(self, **overrides) -> DoubleMovingAverageTrendFollowing:
        values = {
            "instrument_id": self.instrument_id,
            "bar_type": self.bar_type,
            "ssl_length": 2,
            "ma_type": "SMA",
        }
        values.update(overrides)
        return DoubleMovingAverageTrendFollowing(
            DoubleMovingAverageTrendFollowingConfig(**values),
        )

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DoubleMovingAverageTrendFollowingConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ssl_length=32,
            ma_type="SMA",
            warmup_days=32,
        )
        self.assertEqual(config.ssl_length, 32)
        self.assertEqual(config.ma_type, "SMA")
        self.assertEqual(config.leverage * config.order_fraction, 1.0)

    def test_channel_switches_preserve_signal_direction(self) -> None:
        strategy = self._strategy()
        bars = [
            (10.0, 8.0, 9.0),
            (9.0, 7.0, 7.0),
            (10.0, 8.0, 11.0),
            (11.0, 9.0, 8.0),
        ]
        signals = [strategy._advance_channel(*bar) for bar in bars]
        self.assertEqual(signals, [0, 0, 1, -1])

    def test_channel_holds_direction_inside_bands(self) -> None:
        strategy = self._strategy()
        strategy._advance_channel(10.0, 8.0, 9.0)
        strategy._advance_channel(9.0, 7.0, 7.0)
        self.assertEqual(strategy._channel_direction, -1)
        signal = strategy._advance_channel(10.0, 8.0, 8.5)
        self.assertEqual(signal, 0)
        self.assertEqual(strategy._channel_direction, -1)

    def test_all_source_ma_types_are_supported(self) -> None:
        for ma_type in ("SMA", "EMA", "WMA"):
            strategy = self._strategy(ma_type=ma_type)
            strategy._advance_channel(10.0, 8.0, 9.0)
            strategy._advance_channel(11.0, 9.0, 12.0)
            self.assertEqual(strategy._channel_direction, 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DoubleMovingAverageTrendFollowingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.ssl_length)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))


if __name__ == "__main__":
    unittest.main()
