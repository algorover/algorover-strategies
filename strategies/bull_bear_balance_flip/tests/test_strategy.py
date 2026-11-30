import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_bear_balance_flip import BullBearBalanceFlip, BullBearBalanceFlipConfig
from strategies.bull_bear_balance_flip.strategy import _compute_value


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = BullBearBalanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.6, max_equivalent_leverage=1.0,
        )
        self.strategy = BullBearBalanceFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.buy_level, 15.0)

    def test_value_uses_prev_close_vs_current_open(self) -> None:
        # prev bar bearish (95<100); current bullish with open below prev close.
        value = _compute_value(
            close=100.0,
            open_=90.0,
            high=101.0,
            low=89.0,
            prev_close=95.0,
            prev_open=100.0,
        )
        self.assertEqual(value, 6.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            o = close - 200.0
            h = close + 500.0
            l = close - 500.0
            self.strategy._advance(_bar(self.bar_type, o, h, l, close, index), trade=False)
            close += 300.0 if index % 2 == 0 else -250.0
        result = self.strategy._advance(
            _bar(self.bar_type, close - 100, close + 800, close - 800, close, 30),
            trade=True,
        )
        self.assertIn(result, (-1, 0, 1))

    def test_managed_sizing_and_reduce_only_protection(self) -> None:
        strategy = BullBearBalanceFlip(
            BullBearBalanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.6, max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.bull_bear_balance_flip.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._qty(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 0.6)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())
        source = (Path(__file__).parents[1] / "strategy.py").read_text()
        self.assertIn("def _loss_stop_hit(self, close: float)", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
