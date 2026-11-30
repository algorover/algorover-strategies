import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma20_vol_spike_sr_bracket_flip import (
    Sma20VolSpikeSrBracketFlip,
    Sma20VolSpikeSrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 50:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.2f}"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma20VolSpikeSrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(Sma20VolSpikeSrBracketFlip(config).config.ma_period, 20)

    def test_advance_smoke(self) -> None:
        config = Sma20VolSpikeSrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = Sma20VolSpikeSrBracketFlip(config)
        n_bars = min(3000, config.warmup_days * 1)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 7 - 3) * 200.0
            strategy._advance(_bar(i, price, volume=150.0 + i), trade=False)


if __name__ == "__main__":
    unittest.main()
