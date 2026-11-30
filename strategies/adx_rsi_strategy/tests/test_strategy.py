from __future__ import annotations

import unittest

from strategies.adx_rsi_strategy.strategy import SourceAdx
from strategies.adx_rsi_strategy.strategy import source_exit_prices
from strategies.adx_rsi_strategy.strategy import source_signal


class SourceSignalTest(unittest.TestCase):
    def test_default_reverse_maps_overbought_to_long(self) -> None:
        self.assertEqual(
            source_signal(
                rsi=81.0,
                adx=29.0,
                oversold=30.0,
                overbought=80.0,
                adx_level=30.0,
                reverse_trades=True,
                direction=0,
            ),
            1,
        )

    def test_default_reverse_maps_oversold_to_short(self) -> None:
        self.assertEqual(
            source_signal(
                rsi=29.0,
                adx=29.0,
                oversold=30.0,
                overbought=80.0,
                adx_level=30.0,
                reverse_trades=True,
                direction=0,
            ),
            -1,
        )

    def test_source_uses_strict_low_adx_gate(self) -> None:
        for adx in (30.0, 31.0):
            self.assertEqual(
                source_signal(
                    rsi=81.0,
                    adx=adx,
                    oversold=30.0,
                    overbought=80.0,
                    adx_level=30.0,
                    reverse_trades=True,
                    direction=0,
                ),
                0,
            )

    def test_direction_gate_preserves_allowed_side(self) -> None:
        self.assertEqual(
            source_signal(
                rsi=29.0,
                adx=10.0,
                oversold=30.0,
                overbought=80.0,
                adx_level=30.0,
                reverse_trades=False,
                direction=-1,
            ),
            0,
        )


class SourceIndicatorAndExitTest(unittest.TestCase):
    def test_adx_requires_both_wilder_warmups(self) -> None:
        adx = SourceAdx(di_length=14, smoothing=14)
        for index in range(27):
            price = 100.0 + index
            adx.update(price + 1.0, price - 1.0, price)
            self.assertFalse(adx.initialized)
        adx.update(128.0, 126.0, 127.0)
        self.assertTrue(adx.initialized)
        self.assertAlmostEqual(adx.value or 0.0, 100.0)

    def test_long_source_exit_prices(self) -> None:
        stop_loss, take_profit = source_exit_prices(
            side=1,
            average_entry=100.0,
            swing_low=90.0,
            swing_high=110.0,
            atr=5.0,
            sl_expander=0.2,
            tp_expander=0.4,
        )
        self.assertEqual(stop_loss, 89.0)
        self.assertEqual(take_profit, 112.0)

    def test_short_source_exit_prices(self) -> None:
        stop_loss, take_profit = source_exit_prices(
            side=-1,
            average_entry=100.0,
            swing_low=90.0,
            swing_high=110.0,
            atr=5.0,
            sl_expander=0.2,
            tp_expander=0.4,
        )
        self.assertEqual(stop_loss, 111.0)
        self.assertEqual(take_profit, 88.0)


if __name__ == "__main__":
    unittest.main()
