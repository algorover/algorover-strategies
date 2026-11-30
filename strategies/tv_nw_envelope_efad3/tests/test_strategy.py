import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_nw_envelope_efad3 import TvNwEnvelopeEfad3, TvNwEnvelopeEfad3Config


class PackageTests(unittest.TestCase):
    def test_config(self):
        c = TvNwEnvelopeEfad3Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        TvNwEnvelopeEfad3(c)


if __name__ == "__main__":
    unittest.main()
