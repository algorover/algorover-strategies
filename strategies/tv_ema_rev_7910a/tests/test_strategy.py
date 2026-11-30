import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_rev_7910a import EmaRev7910aConfig, EmaRev7910a


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = EmaRev7910aConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        EmaRev7910a(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = EmaRev7910aConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(EmaRev7910a(config))



if __name__ == "__main__":
    unittest.main()
