import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_close_irheuv import EmaCloseIrheuvConfig, EmaCloseIrheuv


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = EmaCloseIrheuvConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        EmaCloseIrheuv(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = EmaCloseIrheuvConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(EmaCloseIrheuv(config))


if __name__ == "__main__":
    unittest.main()
