import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_bear_vol_ma_roc_bracket import BullBearVolMaRocBracket, BullBearVolMaRocBracketConfig


def _bar(close: float, ts: int, *, up: bool = True) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    open_ = close - 50.0 if up else close + 50.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 20:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(800),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BullBearVolMaRocBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = BullBearVolMaRocBracket(config)
        self.assertEqual(strategy.config.ma_length, 18)

    def test_advance_synthetic_bars(self):
        config = BullBearVolMaRocBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = BullBearVolMaRocBracket(config)
        price = 60000.0
        for i in range(45):
            price += 80 if i % 2 == 0 else -60
            strategy._advance(_bar(price, i + 1, up=i % 2 == 0), trade=False)


if __name__ == "__main__":
    unittest.main()
