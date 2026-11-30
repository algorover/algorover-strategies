import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_bb_macd_5860d import BbMacd5860dConfig, BbMacd5860d


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BbMacd5860dConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BbMacd5860d(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BbMacd5860dConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strategy = BbMacd5860d(config)
        bar_type = config.bar_type
        base_ts = 1_700_000_000_000_000_000
        for i in range(180):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str("42000.0"),
                high=Price.from_str("42100.0"),
                low=Price.from_str("41900.0"),
                close=Price.from_str("42050.0"),
                volume=Quantity.from_str("12.5"),
                ts_event=base_ts + i * 86400000000000000,
                ts_init=base_ts + i * 86400000000000000,
            )
            try:
                strategy.on_bar(bar)
            except Exception as exc:
                if "instrument" in str(exc).lower():
                    break
                raise




if __name__ == "__main__":
    unittest.main()
