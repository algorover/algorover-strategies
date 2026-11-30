import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.double_seven_ma200_long import DoubleSevenMa200Long, DoubleSevenMa200LongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DoubleSevenMa200LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        DoubleSevenMa200Long(config)

    def test_advance_numeric_path(self) -> None:
        config = DoubleSevenMa200LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma200_length=10,
            lookback_days=5,
        )
        strategy = DoubleSevenMa200Long(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(20):
            close += 8.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 2:.2f}"),
                high=Price.from_str(f"{close + 5:.2f}"),
                low=Price.from_str(f"{close - 5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=True)
            if index >= 12:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
