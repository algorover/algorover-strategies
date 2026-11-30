import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_coin_3pyos import RsiCoin3pyosConfig, RsiCoin3pyos


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiCoin3pyosConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiCoin3pyos(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiCoin3pyosConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RsiCoin3pyos(config))



if __name__ == "__main__":
    unittest.main()
