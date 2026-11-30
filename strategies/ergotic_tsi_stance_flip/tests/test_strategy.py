import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ergotic_tsi_stance_flip import (
    ErgoticTsiStanceFlip,
    ErgoticTsiStanceFlipConfig,
)


def _day_bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 0.1:.2f}"),
        high=Price.from_str(f"{close + 0.5:.2f}"),
        low=Price.from_str(f"{close - 0.5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ErgoticTsiStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ErgoticTsiStanceFlip(config)
        self.assertEqual(strategy.config.r_length, 4)

    def test_advance_runs_without_exception(self) -> None:
        strategy = ErgoticTsiStanceFlip(
            ErgoticTsiStanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                r_length=2,
                s_length=2,
                u_length=2,
                signal_length=2,
            )
        )
        price = 100.0
        for i in range(25):
            price += 0.5 if i % 2 == 0 else -0.3
            strategy._advance(price, trade=False)


if __name__ == "__main__":
    unittest.main()
