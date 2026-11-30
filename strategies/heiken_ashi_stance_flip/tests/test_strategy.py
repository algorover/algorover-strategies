import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.heiken_ashi_stance_flip import HeikenAshiStanceFlip
from strategies.heiken_ashi_stance_flip import HeikenAshiStanceFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 60_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HeikenAshiStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikenAshiStanceFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_synthetic_bars(self):
        config = HeikenAshiStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikenAshiStanceFlip(config)
        price = 50000.0
        for i in range(160):
            price += 80.0 if i % 4 == 0 else -40.0
            strategy._advance(_bar(price, i + 1), trade=False)
        result = strategy._advance(_bar(price, 161), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
