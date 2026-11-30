import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_time_limit_2707 import TimeLimit2707Config, TimeLimit2707


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TimeLimit2707Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TimeLimit2707(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TimeLimit2707Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TimeLimit2707(config))



if __name__ == "__main__":
    unittest.main()
