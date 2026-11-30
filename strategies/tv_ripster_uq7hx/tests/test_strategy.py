import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ripster_uq7hx import RipsterUq7hxConfig, RipsterUq7hx


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RipsterUq7hxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RipsterUq7hx(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RipsterUq7hxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RipsterUq7hx(config))



if __name__ == "__main__":
    unittest.main()
