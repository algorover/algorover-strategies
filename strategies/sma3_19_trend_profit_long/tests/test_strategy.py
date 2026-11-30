import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma3_19_trend_profit_long import Sma319TrendProfitLong, Sma319TrendProfitLongConfig


class Sma319TrendProfitLongTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma319TrendProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Sma319TrendProfitLong(config)
        self.assertEqual(strategy.config.min_profit_pct, 3.0)

    def test_advance_warmup_path(self) -> None:
        config = Sma319TrendProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=2,
            slow_length=3,
            trend_length=3,
        )
        strategy = Sma319TrendProfitLong(config)
        for idx, close in enumerate((10.0, 9.0, 8.0, 7.0, 12.0)):
            long_sig, exit_sig = strategy._advance(close, trade=idx >= 3)
            if idx < 3:
                self.assertFalse(long_sig)
                self.assertFalse(exit_sig)


if __name__ == "__main__":
    unittest.main()
