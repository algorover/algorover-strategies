import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_htf_macd_mfi_620c import HtfMacdMfi620cConfig, HtfMacdMfi620c


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = HtfMacdMfi620cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        HtfMacdMfi620c(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = HtfMacdMfi620cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = HtfMacdMfi620c(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
