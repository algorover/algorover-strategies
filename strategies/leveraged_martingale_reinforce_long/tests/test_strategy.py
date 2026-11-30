import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.leveraged_martingale_reinforce_long import (
    LeveragedMartingaleReinforceLong,
    LeveragedMartingaleReinforceLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, i: int) -> Bar:
    ts = 1_700_000_000_000_000_000 + i * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LeveragedMartingaleReinforceLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.max_orders, 10)

    def test_advance_smoke(self):
        strategy = LeveragedMartingaleReinforceLong(
            LeveragedMartingaleReinforceLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        price = 70000.0
        for i in range(15):
            strategy._advance(_bar(price, i), trade=False)
            price *= 0.99


if __name__ == "__main__":
    unittest.main()
