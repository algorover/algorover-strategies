import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_timeframe_supertrend_rsi import DualTimeframeSupertrendRsi
from strategies.dual_timeframe_supertrend_rsi import DualTimeframeSupertrendRsiConfig
from strategies.dual_timeframe_supertrend_rsi.strategy import _PineRsi
from strategies.dual_timeframe_supertrend_rsi.strategy import signal_from_values


class DualTimeframeSupertrendRsiTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualTimeframeSupertrendRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            atr_period=10,
            supertrend_factor=3.0,
            rsi_period=14,
            rsi_long_threshold=60.0,
            rsi_short_threshold=40.0,
            system_mode="Intraday",
            target_mode="Off",
            target1_value=10.0,
            target2_value=20.0,
            stoploss_mode="Off",
            stoploss_value=10.0,
            trail_stoploss_mode="Off",
            trail_stoploss_value=5.0,
        )
        strategy = DualTimeframeSupertrendRsi(config)
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.target_mode, "Off")

    def test_source_signal_direction_is_preserved(self) -> None:
        self.assertEqual(
            signal_from_values(1, 1, 61.0, 60.0, 40.0),
            (True, False, False, True),
        )
        self.assertEqual(
            signal_from_values(-1, -1, 39.0, 60.0, 40.0),
            (False, True, True, False),
        )
        self.assertEqual(
            signal_from_values(1, -1, 70.0, 60.0, 40.0),
            (False, False, False, True),
        )

    def test_rsi_uses_source_period_and_wilder_path(self) -> None:
        rsi = _PineRsi(14)
        values = [100.0 + index for index in range(15)]
        results = [rsi.update(value) for value in values]
        self.assertTrue(all(value is None for value in results[:14]))
        self.assertEqual(results[14], 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualTimeframeSupertrendRsiConfig(**strategy_data)
        instrument_id = InstrumentId.from_str(str(config.instrument_id))
        bar_type = BarType.from_str(str(config.bar_type))
        self.assertEqual(instrument_id, bar_type.instrument_id)
        self.assertGreater(config.rsi_long_threshold, config.rsi_short_threshold)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(instrument_id))
        self.assertEqual(market["bar_type"], str(bar_type))


if __name__ == "__main__":
    unittest.main()
