import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_volume_indicator_vote_long import (
    MultiVolumeIndicatorVoteLong,
    MultiVolumeIndicatorVoteLongConfig,
)


def _bar(bar_type: BarType, close: float, volume: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = MultiVolumeIndicatorVoteLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rsi_length=5,
            mfi_length=5,
            cmf_length=5,
            fast_vol_length=3,
            slow_vol_length=5,
        )
        self.strategy = MultiVolumeIndicatorVoteLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(20):
            close += 50.0
            vol = 1000.0 + index * 10.0
            self.strategy._advance(_bar(self.bar_type, close, vol, index + 1), trade=True)


if __name__ == "__main__":
    unittest.main()
