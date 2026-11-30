import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chandelier_pct_trail_bracket_flip import ChandelierPctTrailBracketFlip
from strategies.chandelier_pct_trail_bracket_flip import ChandelierPctTrailBracketFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 80:.2f}"),
        low=Price.from_str(f"{close - 80:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ChandelierPctTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ChandelierPctTrailBracketFlip(config)
        self.assertEqual(strategy.config.atr_period, 22)

    def test_advance_warmup_path(self):
        config = ChandelierPctTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ChandelierPctTrailBracketFlip(config)
        price = 50000.0
        for index in range(25):
            wobble = (index % 3) * 120.0
            strategy._advance(bar=_make_bar(price + wobble, index=index), trade=False)
        result = strategy._advance(bar=_make_bar(price, index=25), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
