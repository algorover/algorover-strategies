import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_supertrend_atr_god import MultiSupertrendAtrGod, MultiSupertrendAtrGodConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int, *, volume: float = 1000.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=px,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultiSupertrendAtrGodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(MultiSupertrendAtrGod(config).config.nnatr_length, 100)

    def test_update_smoke(self):
        strategy = MultiSupertrendAtrGod(
            MultiSupertrendAtrGodConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(620):
            strategy._update(_bar(60000.0 + (i % 20) * 10.0, i, volume=5000.0 + i))
        result = strategy._update(_bar(60200.0, 620, volume=8000.0))
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
