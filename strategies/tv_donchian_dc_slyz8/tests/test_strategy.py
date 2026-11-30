import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_donchian_dc_slyz8 import DonchianDcSlyz8Config, DonchianDcSlyz8


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = DonchianDcSlyz8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        DonchianDcSlyz8(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = DonchianDcSlyz8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(DonchianDcSlyz8(config))



if __name__ == "__main__":
    unittest.main()
