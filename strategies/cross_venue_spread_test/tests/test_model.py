from decimal import Decimal as D
import unittest
from ..model import Rules, common_base_step, matched_quantities, signed_spread, entry_signal, exit_signal


class ModelTests(unittest.TestCase):
    def test_different_contract_counts_same_base_quantity(self):
        rules=(Rules(D(1),D('.001')),Rules(D('.01'),D('.1')))
        qty=matched_quantities((D(500),D(500)),(D(60000),D(60300)),rules)
        self.assertEqual(qty,(D('.008'),D('.8')))
        self.assertEqual(qty[0]*rules[0].multiplier,qty[1]*rules[1].multiplier)
        self.assertLessEqual(qty[1]*D('.01')*D(60300),500)

    def test_common_step_handles_non_power_of_ten_lots(self):
        self.assertEqual(common_base_step(D('.0025'),D('.003')),D('.015'))

    def test_small_budget_floors_to_zero_never_rounds_up(self):
        qty=matched_quantities((D(1),D(1)),(D(60000),D(60000)),(Rules(D(1),D('.001')),Rules(D('.01'),D('.1'))))
        self.assertEqual(qty,(0,0))

    def test_more_expensive_venue_limits_both_quantities(self):
        rules=(Rules(D(1),D('.001')),Rules(D(1),D('.001')))
        self.assertEqual(matched_quantities((D(100),D(100)),(D(100),D(200)),rules),(D('.5'),D('.5')))

    def test_buy_low_sell_high_in_either_direction(self):
        for prices,winner in (((D(100),D(101)),0),((D(101),D(100)),1)):
            result=entry_signal(prices,(D('.0005'),D('.0005')),D(30),D(4),D(2))
            self.assertEqual(result[0],winner)

    def test_full_round_trip_cost_blocks_apparent_opportunity(self):
        self.assertIsNone(entry_signal((D(100),D('100.2')),(D('.001'),D('.001')),D(1),D(4),D(2)))

    def test_small_spread_never_forces_orders(self):
        self.assertIsNone(entry_signal((D(100),D('100.1')),(D('.0005'),D('.0005')),D(30),D(4),D(2)))

    def test_convergence_and_direction_reversal_exit(self):
        for prices in ((D(100),D('100.01')),(D(101),D(100))):
            self.assertEqual(exit_signal(prices,0,D(50),60,D(5),D(30),180),'SPREAD_CONVERGED')

    def test_widening_stop_and_timeout(self):
        self.assertEqual(exit_signal((D(100),D(102)),0,D(50),60,D(5),D(30),180),'SPREAD_WIDENED')
        self.assertEqual(exit_signal((D(100),D('100.5')),0,D(50),180,D(5),D(30),180),'MAX_HOLD_TIME')

    def test_invalid_rules_and_prices_fail(self):
        for value in (D(0),D(-1),D('NaN')):
            with self.assertRaises(ValueError):Rules(value,D('.1'))
        with self.assertRaises(ValueError):signed_spread((D(0),D(100)))
