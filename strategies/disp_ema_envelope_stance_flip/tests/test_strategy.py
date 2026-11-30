import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.disp_ema_envelope_stance_flip import (
    DispEmaEnvelopeStanceFlip,
    DispEmaEnvelopeStanceFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 0.5:.2f}"),
        low=Price.from_str(f"{close - 0.5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DispEmaEnvelopeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = DispEmaEnvelopeStanceFlip(config)
        self.assertEqual(strategy.config.displacement, 13)

    def test_advance_synthetic_bars(self):
        config = DispEmaEnvelopeStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = DispEmaEnvelopeStanceFlip(config)
        for i in range(30):
            strategy._advance(_bar(100.0 + (i % 5) * 0.1, i * 1_000_000_000), trade=False)


if __name__ == "__main__":
    unittest.main()
