import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hp_vwap_contour_long import HpVwapContourLong, HpVwapContourLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_int(100),
        ts_event=ts * 3_600_000_000_000,
        ts_init=ts * 3_600_000_000_000,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HpVwapContourLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertIsNotNone(HpVwapContourLong(config))

    def test_advance_synthetic_bars(self):
        config = HpVwapContourLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            hp_length=20,
        )
        strategy = HpVwapContourLong(config)
        for i in range(40):
            strategy._advance(_bar(50000.0 + i * 10.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
