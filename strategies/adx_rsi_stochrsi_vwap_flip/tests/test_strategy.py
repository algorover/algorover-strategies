import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_rsi_stochrsi_vwap_flip import AdxRsiStochrsiVwapFlip, AdxRsiStochrsiVwapFlipConfig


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
        self.config = AdxRsiStochrsiVwapFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rsi_period=5,
            stoch_rsi_period=5,
            adx_period=5,
        )
        self.strategy = AdxRsiStochrsiVwapFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_threshold, 25.0)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(40):
            close += 8.0 if index % 2 else -5.0
            bar = _bar(self.bar_type, close + 20, close - 20, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 35:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
