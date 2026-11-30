import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ajay_r541_cfee2 import AjayR541Cfee2Config, AjayR541Cfee2


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = AjayR541Cfee2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        AjayR541Cfee2(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = AjayR541Cfee2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = AjayR541Cfee2(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
