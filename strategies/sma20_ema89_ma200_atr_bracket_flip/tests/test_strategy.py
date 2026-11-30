import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma20_ema89_ma200_atr_bracket_flip import (
    Sma20Ema89Ma200AtrBracketFlip,
    Sma20Ema89Ma200AtrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, spread: float = 80.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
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
        config = Sma20Ema89Ma200AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = Sma20Ema89Ma200AtrBracketFlip(config)
        self.assertEqual(strategy.config.stop_loss_atr_mult, 2.0)

    def test_advance_warmup_path(self) -> None:
        config = Sma20Ema89Ma200AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            sma_short_length=5,
            ema_medium_length=8,
            sma_long_length=10,
            atr_length=5,
        )
        strategy = Sma20Ema89Ma200AtrBracketFlip(config)
        price = 3000.0
        for index in range(30):
            result = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertIsNone(result)
            price += 5.0
        result = strategy._advance(_make_bar(price, index=30), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("long", result)


if __name__ == "__main__":
    unittest.main()
