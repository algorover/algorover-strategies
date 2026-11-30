import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_stoch_zone_cross_long import AdxStochZoneCrossLong, AdxStochZoneCrossLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, spread: float = 500.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - spread * 0.2:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AdxStochZoneCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = AdxStochZoneCrossLong(config)
        self.assertEqual(strategy.config.adx_threshold, 25.0)

    def test_advance_warmup_path(self) -> None:
        config = AdxStochZoneCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            adx_period=5,
            stoch_k_period=5,
            stoch_smooth_k=2,
            stoch_d_period=2,
        )
        strategy = AdxStochZoneCrossLong(config)
        price = 90000.0
        for index in range(40):
            result = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertIsNone(result)
            price += 200.0
        result = strategy._advance(_make_bar(price, index=40), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsInstance(result[0], bool)


if __name__ == "__main__":
    unittest.main()
