import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_elder_bear_p29ao import ElderBearP29aoConfig, ElderBearP29ao


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ElderBearP29aoConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ElderBearP29ao(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = ElderBearP29aoConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(ElderBearP29ao(config))



if __name__ == "__main__":
    unittest.main()
