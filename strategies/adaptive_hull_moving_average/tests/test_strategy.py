from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_hull_moving_average.strategy import AdaptiveHullMovingAverage
from strategies.adaptive_hull_moving_average.strategy import AdaptiveHullMovingAverageConfig
from strategies.adaptive_hull_moving_average.strategy import AdaptiveHullSignal
from strategies.adaptive_hull_moving_average.strategy import WilderAverage
from strategies.adaptive_hull_moving_average.strategy import hull_moving_average
from strategies.adaptive_hull_moving_average.strategy import weighted_moving_average

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 900_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


def _passthrough_instrument() -> SimpleNamespace:
    return SimpleNamespace(
        multiplier=1.0,
        min_quantity=None,
        min_notional=None,
        make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
    )


class MovingAverageTest(unittest.TestCase):
    def test_weighted_moving_average_uses_newest_highest_weight(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_hull_moving_average_requires_complete_source_windows(self) -> None:
        self.assertIsNone(hull_moving_average([1.0] * 10, 10))
        self.assertAlmostEqual(hull_moving_average([1.0] * 12, 10), 1.0)

    def test_wilder_average_uses_sma_seed_then_recursive_update(self) -> None:
        average = WilderAverage(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)


class AdaptiveHullSignalTest(unittest.TestCase):
    def test_dynamic_length_contracts_when_plugged_and_expands_otherwise(self) -> None:
        signal = AdaptiveHullSignal(
            charger="Volatility",
            min_length=10,
            max_length=20,
            flat_threshold=17,
            adapt_pct=0.1,
        )
        signal.atr14.value = 2.0
        signal.atr46.value = 1.0
        signal.update(source=100.0, high=101.0, low=99.0, close=100.0, volume=1.0)
        self.assertEqual(signal.dynamic_length, 13.5)
        signal.atr14.value = 1.0
        signal.atr46.value = 2.0
        signal.update(source=100.0, high=101.0, low=99.0, close=100.0, volume=1.0)
        self.assertAlmostEqual(signal.dynamic_length, 14.85)

    def test_rejects_unrepresentable_input_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported charger"):
            AdaptiveHullSignal(
                charger="Unknown",
                min_length=172,
                max_length=233,
                flat_threshold=17,
                adapt_pct=0.03141,
            )


class ManagedSizingAndRiskTest(unittest.TestCase):
    def _strategy(self, **overrides) -> AdaptiveHullMovingAverage:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
            "initial_capital": 1_000,
            "leverage": 2.0,
            "order_fraction": 0.25,
        }
        values.update(overrides)
        return AdaptiveHullMovingAverage(AdaptiveHullMovingAverageConfig(**values))

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        strategy = self._strategy()
        strategy.instrument = _passthrough_instrument()
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._size_entry(1, -1, 100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)
        self.assertEqual(payload["context"]["quantity"], 5.0)
        self.assertEqual(payload["context"]["submitted_quantity"], 5.0)
        self.assertEqual(payload["context"]["reversal_exit_quantity"], 0.0)

    def test_rounding_failure_preserves_order_quantity_invalid_event(self) -> None:
        strategy = self._strategy()

        def reject_rounding(raw, round_down):
            raise ValueError("secret-looking arbitrary instrument error")

        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=reject_rounding,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            strategy._submit_entry(1, 0, 100.0)

        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret-looking", output.getvalue())

    def test_exposure_limit_emits_order_sizing_exposure_limit_exceeded(self) -> None:
        strategy = self._strategy(leverage=1.0, order_fraction=0.5, max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1)
        strategy.instrument = _passthrough_instrument()
        output = io.StringIO()
        with redirect_stdout(output):
            strategy._submit_entry(1, 0, 100.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        from unittest.mock import PropertyMock, patch

        strategy = self._strategy(
            initial_capital=100_000,
            leverage=10.0,
            order_fraction=0.1,
            stop_loss_pct=5.0,
            max_hold_bars=100,
        )
        strategy.instrument = object()
        strategy._has_pending_orders = lambda: False
        strategy.signal.update = lambda **kwargs: None
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(94.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        from unittest.mock import PropertyMock, patch

        strategy = self._strategy(
            initial_capital=100_000,
            leverage=10.0,
            order_fraction=0.1,
            stop_loss_pct=50.0,
            max_hold_bars=3,
        )
        strategy.instrument = object()
        strategy._has_pending_orders = lambda: False
        strategy.signal.update = lambda **kwargs: None
        strategy._entry_price = 100.0
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)


if __name__ == "__main__":
    unittest.main()
