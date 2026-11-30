import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_vortex_moving_average import (
    DualVortexMovingAverage,
    DualVortexMovingAverageConfig,
)


class DualVortexMovingAverageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualVortexMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            short_vortex_period=15,
            long_vortex_period=25,
            vortex_power=5.0,
            short_ma_period=20,
            long_ma_period=29,
            vortex_stabilize=1.0,
            ma_stabilize=1.0,
        )
        strategy = DualVortexMovingAverage(config)
        self.assertEqual(strategy.config.long_ma_period, 29)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_cross_signal_preserves_direction(self):
        self.assertEqual(DualVortexMovingAverage.cross_signal(-0.1, 0.2), 1)
        self.assertEqual(DualVortexMovingAverage.cross_signal(0.1, -0.2), -1)
        self.assertEqual(DualVortexMovingAverage.cross_signal(0.1, 0.2), 0)
        self.assertEqual(DualVortexMovingAverage.cross_signal(None, 0.2), 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = DualVortexMovingAverageConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertFalse(preset["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
