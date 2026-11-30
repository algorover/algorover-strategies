import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_rsi_swing_mtf_flip import HtfRsiSwingMtfFlip, HtfRsiSwingMtfFlipConfig


class HtfRsiSwingMtfFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.strategy = HtfRsiSwingMtfFlip(
            HtfRsiSwingMtfFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ),
        )

    def test_defaults(self) -> None:
        self.assertEqual(self.strategy.config.rsi_length, 2)
        self.assertEqual(self.strategy.config.swing_bars_back, 11)

    def test_advance_runs_without_error(self) -> None:
        htf = self.strategy.htf_bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(40):
            close = 50000.0 + i * 200.0
            bar = Bar(
                bar_type=htf,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 3_600_000_000_000,
                ts_init=ts + i * 3_600_000_000_000,
            )
            self.strategy._advance_htf(bar)
        daily = self.strategy.config.bar_type
        bar = Bar(
            bar_type=daily,
            open=Price.from_str("52000.00"),
            high=Price.from_str("53000.00"),
            low=Price.from_str("51000.00"),
            close=Price.from_str("52500.00"),
            volume=Quantity.from_str("1"),
            ts_event=ts + 40 * 3_600_000_000_000,
            ts_init=ts + 40 * 3_600_000_000_000,
        )
        result = self.strategy._advance_signal(bar, trade=True)
        self.assertTrue(result is None or isinstance(result, dict))


if __name__ == "__main__":
    unittest.main()
