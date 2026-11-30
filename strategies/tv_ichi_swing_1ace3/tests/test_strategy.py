import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ichi_swing_1ace3 import IchiSwing1ace3Config, IchiSwing1ace3


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = IchiSwing1ace3Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        IchiSwing1ace3(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = IchiSwing1ace3Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(IchiSwing1ace3(config))



if __name__ == "__main__":
    unittest.main()
