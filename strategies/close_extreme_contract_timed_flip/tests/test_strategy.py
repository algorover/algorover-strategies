import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_extreme_contract_timed_flip import (
    CloseExtremeContractTimedFlip,
    CloseExtremeContractTimedFlipConfig,
)


def _bar(bar_type: BarType, close: float, high: float, low: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=px,
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CloseExtremeContractTimedFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseExtremeContractTimedFlip(config)
        self.assertEqual(strategy.config.exit_after_bars, 10)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = CloseExtremeContractTimedFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            highest_close_lookback=5,
            lowest_close_lookback=10,
            range_fast=3,
            range_slow=5,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseExtremeContractTimedFlip(config)
        price = 50000.0
        for index in range(30):
            price += 100.0 if index % 2 == 0 else -80.0
            strategy._advance(
                _bar(bar_type, price, price + 50.0, price - 50.0, index),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()
