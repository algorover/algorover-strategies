import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_tti_vpci_confirm_long import AdxTtiVpciConfirmLong, AdxTtiVpciConfirmLongConfig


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
        self.config = AdxTtiVpciConfirmLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            adx_length=5,
            adx_smooth=5,
            tti_fast=5,
            tti_slow=8,
            tti_signal=3,
            vpci_short=3,
            vpci_long=8,
        )
        self.strategy = AdxTtiVpciConfirmLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_threshold, 30.0)

    def test_advance_numeric_path(self) -> None:
        close = 55000.0
        for index in range(45):
            close += 150.0 if index % 2 else -80.0
            bar = _bar(self.bar_type, close + 300.0, close - 300.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 35:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
