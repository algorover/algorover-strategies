import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_indicator_div_dca_long import (
    MultiIndicatorDivDcaLong,
    MultiIndicatorDivDcaLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultiIndicatorDivDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        MultiIndicatorDivDcaLong(config)

    def test_advance_path(self):
        strategy = MultiIndicatorDivDcaLong(
            MultiIndicatorDivDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            )
        )
        bar_type = strategy.config.bar_type
        for i in range(200):
            close = 100.0 + (i % 11) - 5.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 2.0:.2f}"),
                low=Price.from_str(f"{close - 2.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("500"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=False)
            if result is not None:
                long_sig, vol_dip = result
                self.assertIsInstance(long_sig, bool)
                self.assertIsInstance(vol_dip, bool)


if __name__ == "__main__":
    unittest.main()
