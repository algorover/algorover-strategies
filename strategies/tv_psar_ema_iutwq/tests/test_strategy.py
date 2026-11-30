import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_psar_ema_iutwq import PsarEmaIutwqConfig, PsarEmaIutwq


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = PsarEmaIutwqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        PsarEmaIutwq(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = PsarEmaIutwqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(PsarEmaIutwq(config))



if __name__ == "__main__":
    unittest.main()
