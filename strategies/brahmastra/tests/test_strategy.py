from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from strategies.brahmastra import __all__
from strategies.brahmastra.strategy import Brahmastra, BrahmastraConfig, BrahmastraSignal
from strategies.brahmastra.strategy import _KahlmanFilter
from strategies.brahmastra.strategy import _WeightedMovingAverage
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType
from nautilus_trader.model.objects import Quantity


class WeightedMovingAverageTest(unittest.TestCase):
    def test_uses_linear_weights_with_the_newest_value_heaviest(self) -> None:
        average = _WeightedMovingAverage(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertAlmostEqual(average.update(3.0), 14.0 / 6.0)


class KahlmanFilterTest(unittest.TestCase):
    def test_preserves_recursive_value_and_velocity(self) -> None:
        filter_ = _KahlmanFilter(0.5)
        self.assertEqual(filter_.update(10.0), 10.0)
        self.assertEqual(filter_.update(12.0), 13.0)


class BrahmastraSignalTest(unittest.TestCase):
    def test_returns_source_cross_directions(self) -> None:
        signal = BrahmastraSignal(2, 0.7, use_kahlman=False)
        signal.a, signal.b = 2.0, 1.0
        signal._hma.update = lambda value: 1.0  # type: ignore[method-assign]
        signal._hma3.update = lambda value: 2.0  # type: ignore[method-assign]
        self.assertEqual(signal.update(0.0, 0.0), "LONG")

        signal.a, signal.b = 1.0, 2.0
        signal._hma.update = lambda value: 2.0  # type: ignore[method-assign]
        signal._hma3.update = lambda value: 1.0  # type: ignore[method-assign]
        self.assertEqual(signal.update(0.0, 0.0), "SHORT")

    def test_does_not_treat_equality_as_a_cross(self) -> None:
        signal = BrahmastraSignal(2, 0.7, use_kahlman=False)
        signal.a, signal.b = 1.0, 1.0
        signal._hma.update = lambda value: 1.0  # type: ignore[method-assign]
        signal._hma3.update = lambda value: 2.0  # type: ignore[method-assign]
        self.assertIsNone(signal.update(0.0, 0.0))

    def test_default_length_warms_both_curves_after_26_bars(self) -> None:
        signal = BrahmastraSignal(22, 0.7, use_kahlman=False)
        for value in range(1, 26):
            self.assertIsNone(signal.update(float(value), float(value)))
        signal.update(26.0, 26.0)
        self.assertIsNotNone(signal.a)
        self.assertIsNotNone(signal.b)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["Brahmastra", "BrahmastraConfig"])


class ManagedSizingTest(unittest.TestCase):
    def _strategy(self, *, exposure: float = 0.9) -> Brahmastra:
        config = BrahmastraConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=exposure,
            max_equivalent_leverage=1.0,
        )
        strategy = Brahmastra(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_preserves_reversal_quantity_and_counts_exposure(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with (
            patch(
                "strategies.brahmastra.strategy.sizing_snapshot",
                return_value=(100.0, 20.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0, close_quantity=0.5)
        self.assertAlmostEqual(quantity.as_double(), 2.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["current_gross_exposure"], 20.0)
        self.assertEqual(event["context"]["reserved_open_order_exposure"], 0.0)

        rejecting_strategy = self._strategy(exposure=0.6)
        for snapshot in ((100.0, 100.0, 0.0), (100.0, 100.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.brahmastra.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(rejecting_strategy._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_position_entry_price(self) -> None:
        strategy = self._strategy()
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(87.0, is_long=True, is_short=False))
            self.assertFalse(strategy._loss_exit_hit(89.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
