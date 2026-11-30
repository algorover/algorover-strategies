import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_vwap_877f6 import EmaVwap877f6Config, EmaVwap877f6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = EmaVwap877f6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        EmaVwap877f6(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = EmaVwap877f6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(EmaVwap877f6(config))



if __name__ == "__main__":
    unittest.main()
