import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_rip_ema_filter_short import AtrRipEmaFilterShort, AtrRipEmaFilterShortConfig


class AtrRipEmaFilterShortTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AtrRipEmaFilterShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = AtrRipEmaFilterShort(config)
        self.assertEqual(strategy.config.atr_period, 20)

    def test_advance_numeric_path(self) -> None:
        config = AtrRipEmaFilterShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            atr_period=3,
            smooth_period=2,
            ema_period=5,
            use_ema_filter=False,
        )
        strategy = AtrRipEmaFilterShort(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(20):
            close += 0.5 if index % 2 == 0 else -0.2
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.1:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=True)
            if result is not None:
                self.assertIn("short", result)
                break
        else:
            self.fail("expected _advance to return a trade state")


if __name__ == "__main__":
    unittest.main()
