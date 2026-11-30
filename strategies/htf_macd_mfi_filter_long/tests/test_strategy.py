import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_macd_mfi_filter_long import HtfMacdMfiFilterLong, HtfMacdMfiFilterLongConfig


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=index,
        ts_init=index,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HtfMacdMfiFilterLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = HtfMacdMfiFilterLong(config)
        self.assertEqual(strategy.config.fast_length, 7)

    def test_advance_numeric_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
        strategy = HtfMacdMfiFilterLong(
            HtfMacdMfiFilterLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
            )
        )
        close = 50000.0
        for index in range(60):
            entry = strategy._advance(_bar(bar_type, close, index), trade=False)
            self.assertFalse(entry)
            close += 10.0
        entry = strategy._advance(_bar(bar_type, close, 60), trade=True)
        self.assertIsInstance(entry, bool)


if __name__ == "__main__":
    unittest.main()
