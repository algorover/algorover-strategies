import unittest
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_order_bb_sar_atr_breakout_long import (
    MultiOrderBbSarAtrBreakoutLong,
    MultiOrderBbSarAtrBreakoutLongConfig,
)
from strategies.multi_order_bb_sar_atr_breakout_long.strategy import _average_open_price


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MultiOrderBbSarAtrBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=10,
            ema_length=10,
            atr_length=5,
            atr_ma_length=10,
            warmup_days=5,
        )
        self.strategy = MultiOrderBbSarAtrBreakoutLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_layers, 5)

    def test_average_open_price_reads_position_instead_of_net_quantity(self) -> None:
        position = SimpleNamespace(avg_px_open="64.703")
        self.assertEqual(_average_open_price([position], 60.0), 64.703)
        self.assertEqual(_average_open_price([], 60.0), 60.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(15):
            close += 20.0
            bar = Bar(
                self.bar_type,
                Price.from_str(f"{close - 10:.1f}"),
                Price.from_str(f"{close + 30:.1f}"),
                Price.from_str(f"{close - 20:.1f}"),
                Price.from_str(f"{close:.1f}"),
                Quantity.from_str("8"),
                index + 1,
                index + 1,
            )
            result = self.strategy._advance(bar, trade=True)
            if result is not None:
                long_entry, exit_all = result
                self.assertIsInstance(long_entry, bool)
                self.assertIsInstance(exit_all, bool)


if __name__ == "__main__":
    unittest.main()
