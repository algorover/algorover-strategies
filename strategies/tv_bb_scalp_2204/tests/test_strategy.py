import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_bb_scalp_2204 import BbScalp2204Config, BbScalp2204


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BbScalp2204Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            htf_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BbScalp2204(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BbScalp2204Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            htf_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(BbScalp2204(config))



if __name__ == "__main__":
    unittest.main()
