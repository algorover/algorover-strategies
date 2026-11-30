import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_ao_adx_diplus_long import CciAoAdxDiplusLong, CciAoAdxDiplusLongConfig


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
        self.config = CciAoAdxDiplusLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            cci_period=5,
            ao_fast_length=2,
            ao_slow_length=4,
            di_length=3,
            adx_smoothing=3,
        )
        self.strategy = CciAoAdxDiplusLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_min, 25.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 100.0 if index % 2 else -50.0
            bar = _bar(self.bar_type, close + 200.0, close - 200.0, close, index)
            buy, sell = self.strategy._advance(bar, trade=False)
            if index >= 35:
                self.assertIsInstance(buy, bool)
                self.assertIsInstance(sell, bool)


if __name__ == "__main__":
    unittest.main()
