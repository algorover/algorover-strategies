import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wavetrend_hourly_channel_risk_bracket_flip import (
    WavetrendHourlyChannelRiskBracketFlip,
    WavetrendHourlyChannelRiskBracketFlipConfig,
)


def _bar(spec: str, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str(f"ETHUSDT-PERP.BINANCE-{spec}")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(200),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = WavetrendHourlyChannelRiskBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = WavetrendHourlyChannelRiskBracketFlip(config)
        self.assertEqual(strategy.config.rr_ratio, 3.0)

    def test_advance_synthetic_bars(self) -> None:
        config = WavetrendHourlyChannelRiskBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = WavetrendHourlyChannelRiskBracketFlip(config)
        for i in range(50):
            strategy._on_hourly(_bar("1-HOUR-LAST-EXTERNAL", 3000.0 + i, i))
            strategy._advance(_bar("1-MINUTE-LAST-EXTERNAL", 3000.0 + i * 0.1, i), trade=False)


if __name__ == "__main__":
    unittest.main()
