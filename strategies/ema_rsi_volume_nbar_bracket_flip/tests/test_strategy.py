import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_volume_nbar_bracket_flip import (
    EmaRsiVolumeNbarBracketFlip,
    EmaRsiVolumeNbarBracketFlipConfig,
)


def _bar(
    bar_type: BarType,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EmaRsiVolumeNbarBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_short_length=5,
            ema_long_length=10,
            vol_lookback=5,
            n_bars=3,
        )
        self.strategy = EmaRsiVolumeNbarBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(40):
            close += 6.0
            bar = _bar(
                self.bar_type,
                high=close + 20.0,
                low=close - 10.0,
                close=close,
                volume=200.0,
                ts=index,
            )
            long_sig, short_sig = self.strategy._advance(bar, trade=True)
            if index >= 35:
                self.assertIsInstance(long_sig, bool)
                self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
