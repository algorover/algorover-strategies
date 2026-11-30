import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ict_session_judas_bracket_flip import (
    IctSessionJudasBracketFlip,
    IctSessionJudasBracketFlipConfig,
)


def _bar(close: float, ts_ns: int) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close + 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(500),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def _ts(hour: int, minute: int = 0) -> int:
    dt = datetime(2026, 1, 15, hour, minute, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1e9)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = IctSessionJudasBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = IctSessionJudasBracketFlip(config)
        self.assertEqual(strategy.config.stop_ticks, 10)

    def test_advance_synthetic_bars(self) -> None:
        config = IctSessionJudasBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = IctSessionJudasBracketFlip(config)
        for i, h in enumerate([3, 9, 11, 20]):
            strategy._advance(_bar(3000.0 + i, _ts(h)), trade=False)


if __name__ == "__main__":
    unittest.main()
