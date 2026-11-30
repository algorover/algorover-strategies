import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.iftcombo_cci_rsi_stoch_mfi_bracket_flip import (
    IftcomboCciRsiStochMfiBracketFlip,
    IftcomboCciRsiStochMfiBracketFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = IftcomboCciRsiStochMfiBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            cci_length=3,
            wma_length=3,
            rsi_length=3,
            stoch_length=3,
            mfi_length=3,
        )
        self.strategy = IftcomboCciRsiStochMfiBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.signal_long_threshold, -0.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 200.0 if index % 2 else -150.0
            bar = _bar(
                self.bar_type,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 30:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
