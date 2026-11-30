import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.emd_bandpass_mean_peak_flip import EmdBandpassMeanPeakFlip, EmdBandpassMeanPeakFlipConfig


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=px,
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmdBandpassMeanPeakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmdBandpassMeanPeakFlip(config)
        self.assertEqual(strategy.config.length, 20)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = EmdBandpassMeanPeakFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            length=5,
            peak_avg_length=10,
        )
        strategy = EmdBandpassMeanPeakFlip(config)
        price = 50000.0
        for index in range(30):
            price += 50.0 if index % 3 == 0 else -30.0
            strategy._advance(_bar(bar_type, price, index), trade=False)


if __name__ == "__main__":
    unittest.main()
