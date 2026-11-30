import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_golden_retrace_tsl_long import FibGoldenRetraceTslLong, FibGoldenRetraceTslLongConfig


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = FibGoldenRetraceTslLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            price_lookback=20,
            swing_length=1,
        )
        self.strategy = FibGoldenRetraceTslLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.price_lookback, 20)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 400.0 if index % 3 else -300.0
            bar = _bar(
                self.bar_type,
                high=close + 200.0,
                low=close - 200.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 25:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
