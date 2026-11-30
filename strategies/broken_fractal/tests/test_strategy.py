from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.broken_fractal import __all__
from strategies.broken_fractal.strategy import BrokenFractal
from strategies.broken_fractal.strategy import BrokenFractalConfig
from strategies.broken_fractal.strategy import BrokenFractalSignals
from strategies.broken_fractal.strategy import SourceBar


def source_bar(open_: float, high: float, low: float, close: float) -> SourceBar:
    """Build the compact OHLC structure used by signal tests."""
    return SourceBar(open_, high, low, close)


class BrokenFractalSignalsTest(unittest.TestCase):
    def test_n_two_confirms_up_fractal_then_buys_on_high_crossover(self) -> None:
        signals = BrokenFractalSignals(n=2)
        bars = [
            source_bar(9.0, 10.0, 5.0, 9.0),
            source_bar(9.0, 11.0, 4.0, 9.0),
            source_bar(9.0, 12.0, 1.0, 9.0),
            source_bar(9.0, 11.0, 4.0, 9.0),
            source_bar(9.0, 10.0, 5.0, 9.0),
            source_bar(13.0, 14.0, 8.0, 13.0),
        ]
        results = [signals.update(bar) for bar in bars]
        self.assertEqual(results, [None, None, None, None, None, "BUY"])
        self.assertEqual(signals.fractal_counter, 1)
        self.assertEqual(signals.high_at_down_fractal, 12.0)
        self.assertEqual(signals.low_at_up_fractal, 1.0)

    def test_n_two_confirms_down_fractal_then_sells_on_intrabar_cross(self) -> None:
        signals = BrokenFractalSignals(n=2)
        bars = [
            source_bar(5.0, 10.0, 5.0, 5.0),
            source_bar(5.0, 11.0, 4.0, 5.0),
            source_bar(5.0, 9.0, 1.0, 5.0),
            source_bar(5.0, 10.0, 4.0, 5.0),
            source_bar(5.0, 11.0, 5.0, 5.0),
            source_bar(5.0, 15.0, 6.0, 5.0),
            source_bar(5.0, 12.0, 5.0, 5.0),
            source_bar(5.0, 11.0, 4.0, 5.0),
            source_bar(2.0, 7.0, 0.5, 0.5),
        ]
        results = [signals.update(bar) for bar in bars]
        self.assertEqual(results, [None] * 8 + ["SELL"])
        self.assertEqual(signals.fractal_counter, -1)
        self.assertEqual(signals.low_at_up_fractal, 1.0)

    def test_opposite_fractal_resets_counter_before_increment(self) -> None:
        signals = BrokenFractalSignals(n=1)
        signals.update(source_bar(5.0, 5.0, 1.0, 4.0))
        signals.update(source_bar(5.0, 8.0, 3.0, 5.0))
        signals.update(source_bar(5.0, 5.0, 1.0, 4.0))
        self.assertEqual(signals.fractal_counter, -1)
        signals.update(source_bar(5.0, 7.0, 4.0, 5.0))
        signals.update(source_bar(5.0, 8.0, 2.0, 5.0))
        signals.update(source_bar(5.0, 7.0, 4.0, 5.0))
        self.assertEqual(signals.fractal_counter, 1)

    def test_invalid_n_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "n must be 1 or 2"):
            BrokenFractalSignals(n=3)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exports = [getattr(__import__("strategies.broken_fractal", fromlist=[name]), name) for name in __all__]
        configs = [item for item in exports if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exports if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [BrokenFractalConfig])
        self.assertEqual(strategies, [BrokenFractal])

    def test_managed_sizing_counts_current_and_reserved_reversal_exposure(self) -> None:
        config = BrokenFractalConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.9,
            max_equivalent_leverage=1.0,
        )
        strategy = BrokenFractal(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.broken_fractal.strategy.sizing_snapshot",
                return_value=(100.0, 20.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0, close_quantity=0.5)
        self.assertAlmostEqual(quantity.as_double(), 2.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["current_gross_exposure"], 20.0)

        rejecting = BrokenFractal(
            BrokenFractalConfig(
                instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.6,
                max_equivalent_leverage=1.0,
            )
        )
        rejecting.instrument = strategy.instrument
        for snapshot in ((100.0, 100.0, 0.0), (100.0, 100.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.broken_fractal.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(rejecting._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_average_fill(self) -> None:
        config = BrokenFractalConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.3,
        )
        strategy = BrokenFractal(config)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(87.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(89.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
