import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ann_rsi_supertrend_dir_flip import (
    AnnRsiSupertrendDirFlip,
    AnnRsiSupertrendDirFlipConfig,
)
from strategies.ann_rsi_supertrend_dir_flip._ann_rsi_weights import ann_output, tanh


def _bar(close: float, ts: int, volume: int = 100) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_ann_activation_is_stable_for_extreme_inputs(self):
        self.assertEqual(tanh(1000.0), 1.0)
        self.assertEqual(tanh(-1000.0), -1.0)
        self.assertTrue(-1.0 <= ann_output([1000.0, -1000.0, 500.0, -500.0, 100.0, -100.0]) <= 1.0)

    def test_config_constructs(self):
        config = AnnRsiSupertrendDirFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = AnnRsiSupertrendDirFlip(config)
        self.assertEqual(strategy.config.rsi_period, 21)

    def test_advance_synthetic_bars(self):
        config = AnnRsiSupertrendDirFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = AnnRsiSupertrendDirFlip(config)
        for i in range(60):
            strategy._advance(_bar(50000.0 + i * 25.0, i * 1_000_000_000, volume=100 + i), trade=False)


if __name__ == "__main__":
    unittest.main()
