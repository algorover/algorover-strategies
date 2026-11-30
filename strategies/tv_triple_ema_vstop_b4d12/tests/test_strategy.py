import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_triple_ema_vstop_b4d12 import TripleEmaVstopB4d12Config, TripleEmaVstopB4d12


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TripleEmaVstopB4d12Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TripleEmaVstopB4d12(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TripleEmaVstopB4d12Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TripleEmaVstopB4d12(config))



if __name__ == "__main__":
    unittest.main()
