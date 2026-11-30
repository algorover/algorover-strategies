from __future__ import annotations

import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.big_candle import BigCandleConfig
from strategies.big_candle import BigCandleStrategy
from strategies.big_candle import __all__
from strategies.big_candle.strategy import SourceAdx
from strategies.big_candle.strategy import SourceEma
from strategies.big_candle.strategy import SourceSupertrend
from strategies.big_candle.strategy import big_candle_signal
from strategies.big_candle.strategy import exit_triggered


class BigCandleSignalTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["BigCandleConfig", "BigCandleStrategy"])
        self.assertTrue(issubclass(BigCandleConfig, StrategyConfig))
        self.assertTrue(issubclass(BigCandleStrategy, Strategy))

    def test_long_signal_preserves_source_direction(self) -> None:
        signal = big_candle_signal(
            open_price=100.0,
            high=106.0,
            low=99.0,
            close=105.0,
            volume=2000.0,
            average_range=6.0,
            average_volume=1500.0,
            ema=102.0,
            adx=40.0,
            supertrend_direction=-1,
        )
        self.assertEqual(signal, 1)

    def test_short_signal_preserves_source_direction(self) -> None:
        signal = big_candle_signal(
            open_price=100.0,
            high=101.0,
            low=94.0,
            close=95.0,
            volume=2000.0,
            average_range=6.0,
            average_volume=1500.0,
            ema=98.0,
            adx=40.0,
            supertrend_direction=1,
        )
        self.assertEqual(signal, -1)

    def test_strict_adx_and_range_boundaries_do_not_signal(self) -> None:
        for adx in (30.0, 50.0):
            with self.subTest(adx=adx):
                signal = big_candle_signal(
                    open_price=100.0,
                    high=106.0,
                    low=100.0,
                    close=105.0,
                    volume=2000.0,
                    average_range=6.0,
                    average_volume=1500.0,
                    ema=102.0,
                    adx=adx,
                    supertrend_direction=-1,
                )
                self.assertEqual(signal, 0)

    def test_long_and_short_exit_levels_are_symmetric(self) -> None:
        self.assertTrue(
            exit_triggered(
                side=1,
                average_price=100.0,
                high=101.3,
                low=99.0,
                stop_loss_pct=9.0,
                take_profit_pct=1.3,
                tick_size=0.01,
            ),
        )
        self.assertTrue(
            exit_triggered(
                side=-1,
                average_price=100.0,
                high=109.01,
                low=99.0,
                stop_loss_pct=9.0,
                take_profit_pct=1.3,
                tick_size=0.01,
            ),
        )
        self.assertFalse(
            exit_triggered(
                side=1,
                average_price=100.0,
                high=101.29,
                low=91.01,
                stop_loss_pct=9.0,
                take_profit_pct=1.3,
                tick_size=0.01,
            ),
        )

    def test_exit_levels_use_source_tick_rounding(self) -> None:
        self.assertTrue(
            exit_triggered(
                side=1,
                average_price=101.0,
                high=102.0,
                low=91.5,
                stop_loss_pct=9.0,
                take_profit_pct=1.3,
                tick_size=1.0,
            ),
        )

    def test_indicators_initialize_and_reset(self) -> None:
        adx = SourceAdx(2, 2)
        ema = SourceEma(2)
        supertrend = SourceSupertrend(2.0, 2)
        for high, low, close in ((11.0, 9.0, 10.0), (12.0, 10.0, 11.0), (13.0, 11.0, 12.0), (14.0, 12.0, 13.0)):
            adx.update(high, low, close)
            ema.update(close)
            supertrend.update(high, low, close)
        self.assertIsNotNone(adx.value)
        self.assertIsNotNone(ema.value)
        self.assertIsNotNone(supertrend.direction)
        adx.reset()
        ema.reset()
        supertrend.reset()
        self.assertIsNone(adx.value)
        self.assertIsNone(ema.value)
        self.assertIsNone(supertrend.direction)

    def _managed_strategy(self):
        strategy = BigCandleStrategy(BigCandleConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_equity_and_rejects_filled_or_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.big_candle.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._target_quantity(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.big_candle.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._target_quantity(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_opposite_signal_closes_reduce_only_before_deferred_entry(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "_current_side", return_value=-1),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._submit_market_target(1, 100.0)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, 1)

        with (
            patch.object(strategy, "_current_side", return_value=-1),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(100.0))
            enter.assert_not_called()
        with (
            patch.object(strategy, "_current_side", return_value=0),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertTrue(strategy._process_pending_side(100.0))
        enter.assert_called_once_with(1, 100.0)
        self.assertEqual(strategy._pending_side, 0)


if __name__ == "__main__":
    unittest.main()
