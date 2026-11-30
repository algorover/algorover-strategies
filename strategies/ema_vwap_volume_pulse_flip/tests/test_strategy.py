import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_vwap_volume_pulse_flip import EmaVwapVolumePulseFlip, EmaVwapVolumePulseFlipConfig


def _bar(close: float, ts: int, *, bullish: bool = True) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    open_ = close - 20.0 if bullish else close + 20.0
    low = min(open_, close) - 10.0
    high = max(open_, close) + 10.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(500),
        ts_event=ts * 3_600_000_000_000,
        ts_init=ts * 3_600_000_000_000,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaVwapVolumePulseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaVwapVolumePulseFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 9)

    def test_advance_synthetic_bars(self):
        config = EmaVwapVolumePulseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaVwapVolumePulseFlip(config)
        price = 60000.0
        for i in range(30):
            price += 50
            strategy._advance(_bar(price, i + 1, bullish=i % 2 == 0), trade=False)


if __name__ == "__main__":
    unittest.main()
