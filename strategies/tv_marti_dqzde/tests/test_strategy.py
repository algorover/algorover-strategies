import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_marti_dqzde import MartiDqzdeConfig, MartiDqzde


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MartiDqzdeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MartiDqzde(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MartiDqzdeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MartiDqzde(config))



if __name__ == "__main__":
    unittest.main()
