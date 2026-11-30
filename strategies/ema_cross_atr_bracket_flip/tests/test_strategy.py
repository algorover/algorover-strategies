import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_atr_bracket_flip import EmaCrossAtrBracketFlip, EmaCrossAtrBracketFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = EmaCrossAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_length=5,
            slow_length=10,
            atr_length=5,
        )
        self.strategy = EmaCrossAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.fast_length, 5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(25):
            close += 3.0 if index % 2 == 0 else -2.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertEqual(len(result), 4)
        result = self.strategy._advance(_bar(self.bar_type, close + 10.0, 25), trade=True)
        self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
