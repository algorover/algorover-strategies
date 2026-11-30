import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_sma9_rsi_momentum_long import CloseSma9RsiMomentumLong, CloseSma9RsiMomentumLongConfig
from strategies.close_sma9_rsi_momentum_long.strategy import crossed


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSma9RsiMomentumLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        CloseSma9RsiMomentumLong(config)

    def test_advance_path(self):
        config = CloseSma9RsiMomentumLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=3,
            mid_length=5,
            slow_length=7,
            rsi_length=5,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma9RsiMomentumLong(config)
        bar_type = config.bar_type
        price = 100.0
        for i in range(20):
            price += 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price - 0.2:.2f}"),
                high=Price.from_str(f"{price + 0.5:.2f}"),
                low=Price.from_str(f"{price - 0.5:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=False)
            self.assertIsInstance(result, bool)


    def test_pine_cross_is_bidirectional(self):
        self.assertTrue(crossed(10.0, 10.5, 11.0, 10.4))
        self.assertTrue(crossed(11.0, 10.4, 10.0, 10.5))
        self.assertFalse(crossed(10.0, 10.5, 10.1, 10.6))


if __name__ == "__main__":
    unittest.main()
