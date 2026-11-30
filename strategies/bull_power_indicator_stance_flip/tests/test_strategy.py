import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_power_indicator_stance_flip import (
    BullPowerIndicatorStanceFlip,
    BullPowerIndicatorStanceFlipConfig,
)
from strategies.bull_power_indicator_stance_flip.strategy import bull_power_indicator_value


class PackageTests(unittest.TestCase):
    def test_bull_power_value_numeric(self) -> None:
        value = bull_power_indicator_value(
            open_price=100.0,
            high=105.0,
            low=95.0,
            close=98.0,
            prev_close=101.0,
        )
        self.assertGreater(value, 0.0)

    def test_advance_numeric_path(self) -> None:
        config = BullPowerIndicatorStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = BullPowerIndicatorStanceFlip(config)
        bar_type = config.bar_type
        bars = [
            (100.0, 105.0, 95.0, 98.0),
            (98.0, 102.0, 96.0, 97.0),
            (97.0, 99.0, 90.0, 91.0),
            (91.0, 93.0, 88.0, 89.0),
            (89.0, 95.0, 88.0, 94.0),
        ]
        for index, (o, h, l, c) in enumerate(bars):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{o:.2f}"),
                high=Price.from_str(f"{h:.2f}"),
                low=Price.from_str(f"{l:.2f}"),
                close=Price.from_str(f"{c:.2f}"),
                volume=Quantity.from_str("100.0000"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index == 0:
                self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
