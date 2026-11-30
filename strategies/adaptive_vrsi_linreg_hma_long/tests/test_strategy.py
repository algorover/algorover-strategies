import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_vrsi_linreg_hma_long import (
    AdaptiveVrsiLinregHmaLong,
    AdaptiveVrsiLinregHmaLongConfig,
)


def _bar(
    bar_type: BarType,
    close: float,
    volume: float,
    ts: int,
    *,
    open_px: float | None = None,
) -> Bar:
    open_val = open_px if open_px is not None else close
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_val:.2f}"),
        high=Price.from_str(f"{max(open_val, close) + 10:.2f}"),
        low=Price.from_str(f"{min(open_val, close) - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.signal_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.htf_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = AdaptiveVrsiLinregHmaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.signal_type,
            htf_spec="1-HOUR-LAST-EXTERNAL",
            linreg_length=10,
            hma_length=12,
        )
        self.strategy = AdaptiveVrsiLinregHmaLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.linreg_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 120.0 if index % 2 else -90.0
            htf = _bar(self.htf_type, close, 50.0 + index, index)
            self.strategy._update_htf(htf)
            signal = _bar(self.signal_type, close, 200.0 + index, index)
            result = self.strategy._advance_signal(signal, trade=False)
            self.assertIsInstance(result, bool)


if __name__ == "__main__":
    unittest.main()
