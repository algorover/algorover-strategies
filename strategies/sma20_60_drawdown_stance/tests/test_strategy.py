import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma20_60_drawdown_stance import Sma2060DrawdownStance, Sma2060DrawdownStanceConfig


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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = Sma2060DrawdownStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = Sma2060DrawdownStance(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.monthly_ma_length, 20)

    def test_advance_numeric_path(self) -> None:
        price = 50000.0
        for index in range(70):
            result = self.strategy._advance(_bar(self.bar_type, price + index * 10, index), trade=False)
            self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
