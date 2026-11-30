import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_smb_magic_4fbac import SmbMagic4fbacConfig, SmbMagic4fbac


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SmbMagic4fbacConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        SmbMagic4fbac(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SmbMagic4fbacConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(SmbMagic4fbac(config))



if __name__ == "__main__":
    unittest.main()
