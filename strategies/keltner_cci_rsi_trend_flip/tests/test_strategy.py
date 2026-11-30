import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_cci_rsi_trend_flip import KeltnerCciRsiTrendFlip, KeltnerCciRsiTrendFlipConfig


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KeltnerCciRsiTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KeltnerCciRsiTrendFlip(config)
        self.assertEqual(strategy.config.keltner_length, 30)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = KeltnerCciRsiTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            keltner_length=10,
            cci_length=5,
            rsi_period=5,
            volume_ma_length=10,
        )
        strategy = KeltnerCciRsiTrendFlip(config)
        price = 50000.0
        for index in range(40):
            price += 80.0 if index % 2 == 0 else -60.0
            strategy._advance(_bar(bar_type, price, index), trade=False)


if __name__ == "__main__":
    unittest.main()
