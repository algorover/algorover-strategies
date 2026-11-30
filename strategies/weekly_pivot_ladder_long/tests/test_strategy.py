import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.weekly_pivot_ladder_long import WeeklyPivotLadderLong, WeeklyPivotLadderLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = WeeklyPivotLadderLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = WeeklyPivotLadderLong(config)
        self.assertEqual(strategy.config.s1_offset, 155.0)


if __name__ == "__main__":
    unittest.main()
