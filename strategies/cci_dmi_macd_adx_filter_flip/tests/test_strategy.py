import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_dmi_macd_adx_filter_flip import (
    CciDmiMacdAdxFilterFlip,
    CciDmiMacdAdxFilterFlipConfig,
)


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
        self.config = CciDmiMacdAdxFilterFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            cci_period=5,
            dmi_period=3,
            adx_smoothing=3,
            macd_fast_period=3,
            macd_slow_period=5,
            macd_signal_period=2,
        )
        self.strategy = CciDmiMacdAdxFilterFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_threshold, 20.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 80.0 if index % 2 else -40.0
            bar = _bar(self.bar_type, close + 150.0, close - 150.0, close, index)
            result = self.strategy._advance(bar)
            if index >= 35:
                self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
