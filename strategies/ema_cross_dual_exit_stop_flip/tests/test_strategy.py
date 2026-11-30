import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_dual_exit_stop_flip import (
    EmaCrossDualExitStopFlip,
    EmaCrossDualExitStopFlipConfig,
)
from strategies.ema_cross_dual_exit_stop_flip.strategy import _fmz_cross_count


class PackageTests(unittest.TestCase):
    def test_cross_count(self) -> None:
        self.assertEqual(_fmz_cross_count(0, 11.0, 10.0), 1)
        self.assertEqual(_fmz_cross_count(1, 11.0, 10.0), 2)

    def test_config_constructs(self) -> None:
        config = EmaCrossDualExitStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_period, 5)

    def test_advance_synthetic_bars(self) -> None:
        strategy = EmaCrossDualExitStopFlip(
            EmaCrossDualExitStopFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                fast_period=2,
                slow_period=3,
                exit_fast_period=2,
                exit_slow_period=3,
                enter_period=2,
            )
        )
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        price = 50000.0
        for index in range(25):
            price += 200.0 if index % 2 == 0 else -150.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.1f}"),
                high=Price.from_str(f"{price + 50:.1f}"),
                low=Price.from_str(f"{price - 50:.1f}"),
                close=Price.from_str(f"{price:.1f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=(index + 1) * 86_400_000_000_000,
                ts_init=(index + 1) * 86_400_000_000_000,
            )
            strategy._advance(bar, trade=index >= 6)


if __name__ == "__main__":
    unittest.main()
