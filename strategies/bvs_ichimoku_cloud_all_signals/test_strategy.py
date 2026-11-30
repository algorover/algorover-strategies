import unittest

from nautilus_trader.model.enums import OrderSide

from strategies.bvs_ichimoku_cloud_all_signals.strategy import _AtrState
from strategies.bvs_ichimoku_cloud_all_signals.strategy import _IchimokuState
from strategies.bvs_ichimoku_cloud_all_signals.strategy import _exit_side_from_bar
from strategies.bvs_ichimoku_cloud_all_signals.strategy import _signal_direction


class BvsIchimokuCloudAllSignalsTest(unittest.TestCase):
    def test_default_tenkan_kijun_crosses_in_both_directions(self) -> None:
        previous = (100.0, 9.0, 10.0, 12.0, 8.0, -1.0)
        bullish = (101.0, 11.0, 10.0, 12.0, 8.0, 1.0)
        self.assertEqual(
            _signal_direction("Tenkan/Kijun", previous, bullish),
            OrderSide.BUY,
        )

        bearish = (99.0, 8.0, 10.0, 12.0, 8.0, -1.0)
        self.assertEqual(
            _signal_direction("Tenkan/Kijun", bullish, bearish),
            OrderSide.SELL,
        )

    def test_kumo_filter_rejects_cross_below_cloud(self) -> None:
        previous = (9.0, 9.0, 10.0, 12.0, 8.0, -1.0)
        current = (11.0, 11.0, 10.0, 12.0, 8.0, 1.0)
        self.assertIsNone(_signal_direction("Tenkan/Kijun+Kumo", previous, current))

    def test_displaced_cloud_uses_prior_leading_spans(self) -> None:
        state = _IchimokuState(2, 3, 4, 3)
        outputs = [state.update(float(value), float(value - 2)) for value in range(1, 6)]
        self.assertFalse(state.initialized)
        conversion, base, cloud_high, cloud_low = state.update(6.0, 4.0)
        self.assertTrue(state.initialized)
        self.assertEqual((conversion, base), (4.5, 4.0))
        self.assertIsNotNone(cloud_high)
        self.assertIsNotNone(cloud_low)

    def test_exit_touch_returns_closing_side(self) -> None:
        self.assertEqual(
            _exit_side_from_bar(True, 100.0, 106.0, 99.0, 95.0, 105.0),
            OrderSide.SELL,
        )
        self.assertEqual(
            _exit_side_from_bar(False, 100.0, 101.0, 94.0, 105.0, 95.0),
            OrderSide.BUY,
        )

    def test_atr_uses_wilder_smoothing_after_sma_seed(self) -> None:
        atr = _AtrState(3)
        atr.update(11.0, 9.0, 10.0)
        atr.update(13.0, 10.0, 12.0)
        atr.update(14.0, 11.0, 13.0)
        self.assertTrue(atr.initialized)
        self.assertEqual(atr.value, 8.0 / 3.0)
        atr.update(18.0, 12.0, 16.0)
        self.assertAlmostEqual(atr.value, 34.0 / 9.0)


if __name__ == "__main__":
    unittest.main()
