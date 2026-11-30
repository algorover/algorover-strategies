import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_market_dip_scalp_long import BullMarketDipScalpLong, BullMarketDipScalpLongConfig
from strategies.bull_market_dip_scalp_long.strategy import dip_entry_signal, percent_change


class PackageTests(unittest.TestCase):
    def test_percent_change(self) -> None:
        self.assertAlmostEqual(percent_change(98.0, 100.0), -2.0)

    def test_dip_entry_signal(self) -> None:
        self.assertTrue(
            dip_entry_signal(
                overall_pct=-2.5,
                dip_threshold_pct=-2.0,
                ma_value=105.0,
                close=100.0,
            ),
        )

    def test_advance_numeric_path(self) -> None:
        config = BullMarketDipScalpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_length=5,
            lookback_period=1,
        )
        strategy = BullMarketDipScalpLong(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(12):
            close += 0.5 if index % 2 == 0 else -1.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10.0000"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
