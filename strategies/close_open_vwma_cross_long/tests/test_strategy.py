import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_open_vwma_cross_long import CloseOpenVwmaCrossLong, CloseOpenVwmaCrossLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(*, open_: float, close: float, volume: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CloseOpenVwmaCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        CloseOpenVwmaCrossLong(config)

    def test_advance_warmup_and_cross_signals(self) -> None:
        config = CloseOpenVwmaCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ma_length=3,
            warmup_days=30,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseOpenVwmaCrossLong(config)
        for idx in range(3):
            strategy._advance(_bar(open_=100.0, close=101.0, volume=1.0, index=idx), trade=False)
        enter, exit_sig = strategy._advance(
            _bar(open_=100.0, close=105.0, volume=10.0, index=3),
            trade=True,
        )
        self.assertFalse(enter)
        self.assertFalse(exit_sig)
        for idx in range(4, 7):
            strategy._advance(
                _bar(open_=100.0, close=90.0, volume=10.0, index=idx),
                trade=False,
            )
        enter, exit_sig = strategy._advance(
            _bar(open_=100.0, close=120.0, volume=20.0, index=7),
            trade=True,
        )
        self.assertTrue(enter)
        self.assertFalse(exit_sig)


if __name__ == "__main__":
    unittest.main()
