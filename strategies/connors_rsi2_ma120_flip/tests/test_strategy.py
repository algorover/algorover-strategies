import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.connors_rsi2_ma120_flip import ConnorsRsi2Ma120Flip, ConnorsRsi2Ma120FlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ConnorsRsi2Ma120FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ConnorsRsi2Ma120Flip(config)
        self.assertEqual(strategy.config.trend_ma_period, 120)

    def test_advance_synthetic_bars(self):
        config = ConnorsRsi2Ma120FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ConnorsRsi2Ma120Flip(config)
        price = 50000.0
        for i in range(130):
            price += 5.0
            strategy._advance(_bar(price, i + 1), trade=False)
        result = strategy._advance(_bar(price, 131), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
