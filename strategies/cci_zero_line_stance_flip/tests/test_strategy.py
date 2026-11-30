import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_zero_line_stance_flip import CciZeroLineStanceFlip, CciZeroLineStanceFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CciZeroLineStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        CciZeroLineStanceFlip(config)

    def test_advance_numeric_path(self) -> None:
        config = CciZeroLineStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            cci_length=5,
        )
        strategy = CciZeroLineStanceFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(12):
            close += 10.0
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
            stance = strategy._advance(bar, trade=False)
        self.assertIsNone(stance)
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str(f"{close - 2:.2f}"),
            high=Price.from_str(f"{close + 5:.2f}"),
            low=Price.from_str(f"{close - 5:.2f}"),
            close=Price.from_str(f"{close:.2f}"),
            volume=Quantity.from_str("5"),
            ts_event=20,
            ts_init=20,
        )
        trade_stance = strategy._advance(bar, trade=True)
        self.assertIn(trade_stance, (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
