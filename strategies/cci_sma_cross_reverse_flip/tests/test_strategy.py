import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_sma_cross_reverse_flip import (
    CciSmaCrossReverseFlip,
    CciSmaCrossReverseFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CciSmaCrossReverseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertTrue(config.trade_reverse)

    def test_advance_numeric_path(self) -> None:
        config = CciSmaCrossReverseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            cci_length=5,
            fast_ma_length=3,
            slow_ma_length=5,
        )
        strategy = CciSmaCrossReverseFlip(config)
        close = 50000.0
        for index in range(25):
            close += 100.0 if index % 2 == 0 else -80.0
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 50:.1f}"),
                high=Price.from_str(f"{close + 100:.1f}"),
                low=Price.from_str(f"{close - 100:.1f}"),
                close=Price.from_str(f"{close:.1f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            signal = strategy._advance(bar, trade=False)
        self.assertTrue(strategy._fast_sma.initialized)


if __name__ == "__main__":
    unittest.main()
