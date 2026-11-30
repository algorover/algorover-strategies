import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.crypto_hilo_psar_macd_bracket import CryptoHiloPsarMacdBracket, CryptoHiloPsarMacdBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CryptoHiloPsarMacdBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CryptoHiloPsarMacdBracket(config)
        self.assertEqual(strategy.config.macd_fast, 9)


if __name__ == "__main__":
    unittest.main()
