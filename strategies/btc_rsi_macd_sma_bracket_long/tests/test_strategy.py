import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from pathlib import Path

from strategies.btc_rsi_macd_sma_bracket_long import (
    BtcRsiMacdSmaBracketLong,
    BtcRsiMacdSmaBracketLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BtcRsiMacdSmaBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BtcRsiMacdSmaBracketLong(config)
        self.assertEqual(strategy.config.sma_slow_length, 200)

    def test_advance_synthetic_bars(self):
        config = BtcRsiMacdSmaBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sma_fast_length=3,
            sma_medium_length=5,
            sma_slow_length=8,
            rsi_length=5,
            atr_length=5,
            warmup_days=20,
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BtcRsiMacdSmaBracketLong(config)
        bar_type = config.bar_type
        for i in range(25):
            price = 50000.0 + i * 10.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 50:.2f}"),
                low=Price.from_str(f"{price - 50:.2f}"),
                close=Price.from_str(f"{price + 5:.2f}"),
                volume=Quantity.from_str("10.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)

    def test_managed_sizing_and_reduce_only_bracket_exit(self):
        strategy = BtcRsiMacdSmaBracketLong(
            BtcRsiMacdSmaBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100000.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.3,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.btc_rsi_macd_sma_bracket_long.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._qty(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 0.6)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())
        source = (Path(__file__).parents[1] / "strategy.py").read_text()
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
