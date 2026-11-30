from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.grid_dca.strategy import GridDCA
from strategies.grid_dca.strategy import GridDCAConfig
from strategies.grid_dca.strategy import apply_first_buy_fill
from strategies.grid_dca.strategy import capped_order_fraction
from strategies.grid_dca.strategy import tick_cooldown


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> GridDCAConfig:
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return GridDCAConfig(**values)


class GridDCATests(unittest.TestCase):
    def test_default_config_constructs_strategy(self) -> None:
        strategy = GridDCA(make_config())
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertFalse(strategy._cycle_active)
        self.assertEqual(strategy.config.cooldown_bars_after_stop_loss, 3)
        self.assertEqual(strategy.config.max_order_fraction, 0.35)
        self.assertEqual(strategy.config.price_step_pct, 1.5)
        self.assertEqual(strategy.config.take_profit_pct, 1.0)

    def test_initial_fill_activates_cycle_without_safety_count(self) -> None:
        last, safety, active = apply_first_buy_fill(
            role="initial",
            safety_orders_filled=0,
            fill_price=2000.0,
        )
        self.assertEqual(last, 2000.0)
        self.assertEqual(safety, 0)
        self.assertTrue(active)

    def test_safety_fill_increments_once_per_order(self) -> None:
        last, safety, active = apply_first_buy_fill(
            role="safety",
            safety_orders_filled=0,
            fill_price=1960.0,
        )
        self.assertEqual(last, 1960.0)
        self.assertEqual(safety, 1)
        self.assertTrue(active)

    def test_handle_buy_fill_dedupes_partial_fills(self) -> None:
        strategy = GridDCA(make_config())
        order_id = "O-1"
        strategy._pending_order_roles[order_id] = "safety"
        strategy.last_entry_price = 2000.0
        strategy._cycle_active = True

        self.assertTrue(strategy._handle_buy_fill(order_id, 1960.0))
        self.assertEqual(strategy.safety_orders_filled, 1)
        self.assertEqual(strategy.last_entry_price, 1960.0)
        self.assertNotIn(order_id, strategy._pending_order_roles)
        self.assertIn(order_id, strategy._counted_order_ids)

        # A later partial fill of the same order must not increment again.
        self.assertTrue(strategy._handle_buy_fill(order_id, 1958.0))
        self.assertEqual(strategy.safety_orders_filled, 1)
        self.assertEqual(strategy.last_entry_price, 1958.0)

    def test_unknown_buy_fill_after_reset_is_ignored(self) -> None:
        strategy = GridDCA(make_config())
        strategy._pending_order_roles["O-1"] = "safety"
        strategy.last_entry_price = 1960.0
        strategy.safety_orders_filled = 1
        strategy._cycle_active = True
        strategy._counted_order_ids.add("O-1")
        strategy._reset_cycle()

        self.assertFalse(strategy._handle_buy_fill("O-1", 1950.0))
        self.assertIsNone(strategy.last_entry_price)
        self.assertEqual(strategy.safety_orders_filled, 0)
        self.assertFalse(strategy._cycle_active)
        self.assertEqual(strategy._counted_order_ids, set())

    def test_submit_failure_clears_pending_role(self) -> None:
        strategy = GridDCA(make_config())
        order = SimpleNamespace(client_order_id="O-fail")
        strategy.submit_order = MagicMock(side_effect=RuntimeError("submit failed"))  # type: ignore[method-assign]

        with self.assertRaises(RuntimeError):
            strategy._register_and_submit(order, "initial")
        self.assertEqual(strategy._pending_order_roles, {})

    def test_order_failure_callbacks_clear_pending_role(self) -> None:
        strategy = GridDCA(make_config())
        strategy._pending_order_roles["O-1"] = "initial"
        event = SimpleNamespace(client_order_id="O-1")
        strategy.on_order_rejected(event)
        self.assertEqual(strategy._pending_order_roles, {})

        strategy._pending_order_roles["O-2"] = "safety"
        strategy.on_order_denied(SimpleNamespace(client_order_id="O-2"))
        self.assertEqual(strategy._pending_order_roles, {})

    def test_stop_loss_cooldown_blocks_enter_until_exhausted(self) -> None:
        strategy = GridDCA(make_config(cooldown_bars_after_stop_loss=3))
        strategy._cycle_active = True
        strategy._pending_stop_loss_exit = True
        strategy.last_entry_price = 1900.0
        enter_calls: list[float] = []
        strategy._enter = MagicMock(side_effect=lambda *args, **kwargs: enter_calls.append(args[1]))  # type: ignore[method-assign]

        strategy._handle_flat_signal(1800.0)
        self.assertEqual(enter_calls, [])
        self.assertFalse(strategy._cycle_active)
        self.assertFalse(strategy._pending_stop_loss_exit)
        self.assertEqual(strategy._cooldown_bars_remaining, 2)

        strategy._handle_flat_signal(1810.0)
        strategy._handle_flat_signal(1820.0)
        self.assertEqual(enter_calls, [])
        self.assertEqual(strategy._cooldown_bars_remaining, 0)

        strategy._handle_flat_signal(1830.0)
        self.assertEqual(enter_calls, [1830.0])

    def test_cooldown_ticks_down_to_zero(self) -> None:
        self.assertEqual(tick_cooldown(3), 2)
        self.assertEqual(tick_cooldown(1), 0)
        self.assertEqual(tick_cooldown(0), 0)

    def test_order_fraction_is_capped(self) -> None:
        self.assertEqual(capped_order_fraction(0.2, 0.1), 0.1)
        self.assertEqual(capped_order_fraction(0.05, 0.1), 0.05)
        with self.assertRaises(ValueError):
            capped_order_fraction(0.0, 0.1)

    def test_reset_clears_order_tracking_and_cooldown_flag(self) -> None:
        strategy = GridDCA(make_config())
        strategy.last_entry_price = 1900.0
        strategy.safety_orders_filled = 2
        strategy._cycle_active = True
        strategy._pending_order_roles["O-1"] = "safety"
        strategy._counted_order_ids.add("O-1")
        strategy._pending_stop_loss_exit = True
        strategy._cooldown_bars_remaining = 3
        strategy._reset_cycle()
        self.assertIsNone(strategy.last_entry_price)
        self.assertEqual(strategy.safety_orders_filled, 0)
        self.assertFalse(strategy._cycle_active)
        self.assertEqual(strategy._pending_order_roles, {})
        self.assertEqual(strategy._counted_order_ids, set())
        self.assertFalse(strategy._pending_stop_loss_exit)
        # Cooldown remaining is retained until on_reset/on_stop; cycle reset alone
        # only clears exit flag so the flat-branch can arm a fresh cooldown.
        self.assertEqual(strategy._cooldown_bars_remaining, 3)


if __name__ == "__main__":
    unittest.main()
