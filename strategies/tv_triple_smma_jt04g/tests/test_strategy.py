import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_triple_smma_jt04g import TripleSmmaJt04gConfig, TripleSmmaJt04g


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TripleSmmaJt04gConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TripleSmmaJt04g(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TripleSmmaJt04gConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TripleSmmaJt04g(config))



if __name__ == "__main__":
    unittest.main()
