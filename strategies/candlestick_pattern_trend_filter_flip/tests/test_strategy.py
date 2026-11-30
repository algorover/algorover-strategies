import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candlestick_pattern_trend_filter_flip import (
    CandlestickPatternTrendFilterFlip,
    CandlestickPatternTrendFilterFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_: float, close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    hi = max(open_, close) + 1.0
    lo = min(open_, close) - 1.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class CandlestickPatternTrendFilterFlipTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CandlestickPatternTrendFilterFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = CandlestickPatternTrendFilterFlip(config)
        self.assertEqual(strategy.config.fast_ma_length, 14)

    def test_advance_warmup_path(self) -> None:
        config = CandlestickPatternTrendFilterFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ma_length=3,
            slow_ma_length=5,
        )
        strategy = CandlestickPatternTrendFilterFlip(config)
        price = 50000.0
        for index in range(1, 70):
            wobble = (index % 7) * 50.0
            strategy._advance(_bar(price + wobble, price + wobble + 10.0, index), trade=False)
        result = strategy._advance(_bar(price, price + 20.0, 70), trade=True)
        self.assertIsNotNone(result)

    def test_marketplace_slug(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        manifest = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "candlestick-pattern-trend-filter-flip")


if __name__ == "__main__":
    unittest.main()
