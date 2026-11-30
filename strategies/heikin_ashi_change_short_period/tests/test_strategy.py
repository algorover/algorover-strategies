import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.heikin_ashi_change_short_period import HeikinAshiChangeShortPeriod
from strategies.heikin_ashi_change_short_period import HeikinAshiChangeShortPeriodConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, index: int) -> Bar:
    base = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    timestamp = base + index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.4f}"),
        high=Price.from_str(f"{high:.4f}"),
        low=Price.from_str(f"{low:.4f}"),
        close=Price.from_str(f"{close:.4f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_and_signal_direction(self):
        config = HeikinAshiChangeShortPeriodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            change_threshold=0.005,
        )
        strategy = HeikinAshiChangeShortPeriod(config)

        self.assertEqual(strategy._signal_for_change(100.0, 100.6, 0.005, 0), 1)
        self.assertEqual(strategy._signal_for_change(100.0, 99.4, 0.005, 0), -1)
        self.assertEqual(strategy._signal_for_change(100.0, 100.4, 0.005, 0), 0)
        self.assertEqual(strategy._signal_for_change(100.0, 100.6, 0.005, 1), 0)
        self.assertEqual(strategy._signal_for_change(100.0, 99.4, 0.005, 1), -1)

    def test_advance_uses_heikin_ashi_close(self):
        config = HeikinAshiChangeShortPeriodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            change_threshold=0.005,
        )
        strategy = HeikinAshiChangeShortPeriod(config)

        self.assertEqual(strategy._advance(_bar(99, 102, 98, 101, 0), trade=True), 0)
        self.assertEqual(strategy._advance(_bar(100, 103, 99, 102, 1), trade=True), 1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = HeikinAshiChangeShortPeriodConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            change_threshold=strategy_values["change_threshold"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.change_threshold, 0.0)


if __name__ == "__main__":
    unittest.main()
