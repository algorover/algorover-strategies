from __future__ import annotations

import unittest

from strategies.two_hundred_ema_vwap_mfi.strategy import money_flow_index
from strategies.two_hundred_ema_vwap_mfi.strategy import trend_signal


class TwoHundredEmaVwapMfiRulesTest(unittest.TestCase):
    def test_long_signal_requires_every_confirmation(self) -> None:
        signal = trend_signal(
            close=110.0,
            prior_closes=[108.0],
            ema=100.0,
            vwap=105.0,
            mfi=65.0,
            higher_ema=102.0,
            buffer_pct=0.2,
            mfi_buy_threshold=60.0,
            mfi_sell_threshold=40.0,
            consecutive_closes=1,
        )
        self.assertEqual(signal, 1)

    def test_short_signal_requires_every_confirmation(self) -> None:
        signal = trend_signal(
            close=90.0,
            prior_closes=[92.0],
            ema=100.0,
            vwap=95.0,
            mfi=35.0,
            higher_ema=98.0,
            buffer_pct=0.2,
            mfi_buy_threshold=60.0,
            mfi_sell_threshold=40.0,
            consecutive_closes=1,
        )
        self.assertEqual(signal, -1)

    def test_no_signal_when_continuity_fails(self) -> None:
        signal = trend_signal(
            close=110.0,
            prior_closes=[111.0],
            ema=100.0,
            vwap=105.0,
            mfi=65.0,
            higher_ema=102.0,
            buffer_pct=0.2,
            mfi_buy_threshold=60.0,
            mfi_sell_threshold=40.0,
            consecutive_closes=1,
        )
        self.assertEqual(signal, 0)

    def test_mfi_rejects_mismatched_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "lengths must match"):
            money_flow_index([1.0, 2.0], [1.0], 1)

    def test_mfi_returns_extremes_for_one_sided_flow(self) -> None:
        self.assertEqual(money_flow_index([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 2), 100.0)
        self.assertEqual(money_flow_index([3.0, 2.0, 1.0], [1.0, 1.0, 1.0], 2), 0.0)


if __name__ == "__main__":
    unittest.main()
