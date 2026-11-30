import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_adx_rsi_fib_trail_bracket_flip import (
    MacdAdxRsiFibTrailBracketFlip,
    MacdAdxRsiFibTrailBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 80:.2f}"),
        low=Price.from_str(f"{close - 80:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MacdAdxRsiFibTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            macd_fast_length=5,
            macd_slow_length=8,
            macd_signal_length=3,
            macd_lookback=10,
            fib_lookback=8,
            sma_lookback=5,
            rsi_length=5,
            rsi_sma_length=5,
            adx_di_length=5,
            adx_smoothing=5,
            adx_ema_length=5,
        )
        self.strategy = MacdAdxRsiFibTrailBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_constant, 19.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        last = None
        for index in range(120):
            close += 35.0 if index % 2 else -18.0
            last = self.strategy._advance(_bar(self.bar_type, close, index * 3_600_000_000_000), trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
