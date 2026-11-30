import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_wma_cross_point_bracket import EmaWmaCrossPointBracket, EmaWmaCrossPointBracketConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaWmaCrossPointBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_period=3,
            wma_period=5,
        )
        self.strategy = EmaWmaCrossPointBracket(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 1.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(25):
            close += 5.0 if index % 2 == 0 else -3.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertEqual(result, (False, False))
        long_sig, short_sig = self.strategy._advance(_bar(self.bar_type, close + 20.0, 25), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
