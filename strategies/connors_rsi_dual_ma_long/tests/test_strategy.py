import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.connors_rsi_dual_ma_long import ConnorsRsiDualMaLong, ConnorsRsiDualMaLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ConnorsRsiDualMaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConnorsRsiDualMaLong(config)
        self.assertEqual(strategy.config.rsi_length, 2)

    def test_advance_synthetic_bars(self):
        config = ConnorsRsiDualMaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            long_ma_length=10,
            short_ma_length=3,
            rsi_ma_length=4,
        )
        strategy = ConnorsRsiDualMaLong(config)
        for i in range(25):
            strategy._advance(_bar(50000.0 + i * 10.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
