import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monday_decline_reversal_long import (
    MondayDeclineReversalLong,
    MondayDeclineReversalLongConfig,
)


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MondayDeclineReversalLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = MondayDeclineReversalLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        monday_ts = int(datetime(2026, 1, 5, 12, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        bars = [
            _bar(self.bar_type, 110.0, 111.0, 109.0, 110.0, monday_ts),
            _bar(self.bar_type, 109.0, 110.0, 108.0, 109.0, monday_ts + 1),
            _bar(self.bar_type, 108.0, 109.0, 107.0, 108.0, monday_ts + 2),
            _bar(self.bar_type, 107.0, 108.0, 106.0, 107.0, monday_ts + 3),
        ]
        for bar in bars:
            entry_sig, exit_sig = self.strategy._advance(bar, trade=False)
            self.assertIsInstance(entry_sig, bool)
            self.assertIsInstance(exit_sig, bool)


if __name__ == "__main__":
    unittest.main()
