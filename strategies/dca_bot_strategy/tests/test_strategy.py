from __future__ import annotations

import unittest
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dca_bot_strategy.strategy import DCABotStrategy
from strategies.dca_bot_strategy.strategy import DCABotStrategyConfig
from strategies.dca_bot_strategy.strategy import calculate_safety_order_levels
from strategies.dca_bot_strategy.strategy import update_trailing_take_profit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


class DCABotStrategyTests(unittest.TestCase):
    def test_defaults_preserve_fmz_inputs(self) -> None:
        config = DCABotStrategyConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE)
        strategy = DCABotStrategy(config)

        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(config.price_deviation_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 1.0)
        self.assertEqual(config.trailing_take_profit_pct, 0.5)
        self.assertEqual(config.base_order_quote, 10.0)
        self.assertEqual(config.safety_order_quote, 20.0)
        self.assertEqual(config.safety_order_volume_scale, 2.0)
        self.assertEqual(config.safety_order_step_scale, 1.5)
        self.assertEqual(config.max_safety_orders, 5)
        self.assertEqual(config.warmup_days, 1)

    def test_safety_levels_use_recursive_price_and_scaled_quote_size(self) -> None:
        levels = calculate_safety_order_levels(
            anchor_price=100.0,
            price_deviation_pct=1.0,
            safety_order_quote=20.0,
            volume_scale=2.0,
            step_scale=1.5,
            max_safety_orders=3,
        )

        self.assertEqual([level.quote_notional for level in levels], [20.0, 40.0, 80.0])
        self.assertAlmostEqual(levels[0].price, 99.0)
        self.assertAlmostEqual(levels[1].price, 97.515)
        self.assertAlmostEqual(levels[2].price, 95.3209125)

    def test_source_bars_form_epoch_aligned_fifteen_hour_bar(self) -> None:
        config = DCABotStrategyConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE)
        strategy = DCABotStrategy(config)

        def source_bar(open_: float, high: float, close: float, ts_event: int):
            return SimpleNamespace(
                open=SimpleNamespace(as_double=lambda: open_),
                high=SimpleNamespace(as_double=lambda: high),
                close=SimpleNamespace(as_double=lambda: close),
                ts_event=ts_event,
            )

        self.assertIsNone(strategy._aggregate_source_bar(source_bar(100.0, 102.0, 101.0, 1)))
        completed = strategy._aggregate_source_bar(
            source_bar(101.0, 104.0, 103.0, 15 * 60 * 60 * 1_000_000_000),
        )
        self.assertEqual(completed, (100.0, 104.0, 103.0))

    def test_trailing_take_profit_activates_from_close_and_uses_high(self) -> None:
        active, maximum, stop = update_trailing_take_profit(
            average_entry_price=100.0,
            take_profit_pct=1.0,
            trailing_take_profit_pct=0.5,
            close=101.0,
            high=102.0,
            active=False,
            maximum=0.0,
        )

        self.assertTrue(active)
        self.assertEqual(maximum, 102.0)
        self.assertAlmostEqual(stop or 0.0, 101.49)

    def test_trailing_max_does_not_advance_below_activation_close(self) -> None:
        active, maximum, stop = update_trailing_take_profit(
            average_entry_price=100.0,
            take_profit_pct=1.0,
            trailing_take_profit_pct=0.5,
            close=100.5,
            high=103.0,
            active=True,
            maximum=102.0,
        )

        self.assertTrue(active)
        self.assertEqual(maximum, 102.0)
        self.assertAlmostEqual(stop or 0.0, 101.49)

    def test_trailing_take_profit_stays_inactive_before_threshold(self) -> None:
        active, maximum, stop = update_trailing_take_profit(
            average_entry_price=100.0,
            take_profit_pct=1.0,
            trailing_take_profit_pct=0.5,
            close=100.99,
            high=102.0,
            active=False,
            maximum=0.0,
        )

        self.assertFalse(active)
        self.assertEqual(maximum, 0.0)
        self.assertIsNone(stop)


if __name__ == "__main__":
    unittest.main()
