import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multifactor_adx_trend_long import MultifactorAdxTrendLong
from strategies.multifactor_adx_trend_long import MultifactorAdxTrendLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultifactorAdxTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        MultifactorAdxTrendLong(config)

    def test_advance_path(self):
        config = MultifactorAdxTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ma_period=3,
            slow_ma_period=5,
            adx_period=3,
            trendscore_from=2,
            trendscore_to=3,
            warmup_days=5,
        )
        strategy = MultifactorAdxTrendLong(config)
        bar_type = config.bar_type
        for i in range(80):
            close = 100.0 + (i % 7) - 3.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
