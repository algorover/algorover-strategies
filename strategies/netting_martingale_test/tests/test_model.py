"""No credentials, network, native runtime or invented fills in model tests."""
import unittest
from dataclasses import replace

from ..model import D, Frame, Rules, Settings, TestModel


class NettingModelTests(unittest.TestCase):
    mode = 'martingale'

    def model(self, **changes):
        settings = replace(Settings(self.mode, D('1000')), **changes)
        events = []
        model = TestModel(settings, Rules(D('0.01'), D('0.1'), D('0.1'), D('5')),
                          lambda event, **values: events.append((event, values)))
        model.events = events
        return model

    def frame(self, now=0, bid='100', ask='100', equity='10000'):
        return Frame(now, D(bid), D(ask), D(equity) if equity is not None else None)

    def fill(self, model, plan, price='100', quantity=None, fee='0', now=0, terminal=True):
        model.fill(plan.key, f'fill-{plan.key}-{now}', quantity or plan.quantity, D(price), D(fee), now)
        if terminal:
            model.terminal(plan.key)

    def test_immediate_first_order_and_no_assumed_fill(self):
        m = self.model()
        p = m.advance(self.frame())
        self.assertEqual(p.quantity, D('1000'))
        self.assertFalse(p.reduce_only)
        self.assertEqual(m.position, 0)
        self.assertIsNone(m.advance(self.frame(10)))

    def test_contract_multiplier_changes_contract_count(self):
        a = Rules(D('1'), D('0.001')).quantity(D('1000'), D('60000'))
        b = Rules(D('0.01'), D('0.01')).quantity(D('1000'), D('60000'))
        self.assertEqual(a, D('0.016'))
        self.assertEqual(b, D('1.66'))
        self.assertLessEqual(b * D('60000') * D('.01'), D('1000'))

    def test_non_decimal_power_step_is_floored(self):
        r = Rules(D('2'), D('0.25'), D('0.5'), D('20'))
        self.assertEqual(r.quantity(D('31'), D('10')), D('1.5'))
        self.assertFalse(r.valid(D('0.5'), D('10')))
        self.assertFalse(r.valid(D('1.1'), D('10')))
        self.assertTrue(r.valid(D('1.5'), D('10')))

    def test_partial_fill_and_duplicate_fill(self):
        m = self.model()
        p = m.advance(self.frame())
        m.fill(p.key, 'first', D('400'), D('100'), D('.2'), 0)
        m.fill(p.key, 'first', D('400'), D('100'), D('.2'), 0)
        self.assertEqual(m.position, D('400'))
        self.assertEqual(m.fees, D('.2'))
        self.assertIsNone(m.advance(self.frame(5)))
        m.terminal(p.key, 'canceled')
        self.assertEqual(m.position, D('400'))
        self.assertEqual(m.layers_filled, 1)

    def test_stop_loss_bypasses_entry_interval_and_locks_exit(self):
        m = self.model(interval_seconds=60)
        p = m.advance(self.frame())
        self.fill(m, p)
        close = m.advance(self.frame(1, '98', '98'))
        self.assertTrue(close.reduce_only)
        self.assertFalse(close.buy)
        self.assertEqual(close.quantity, m.position)
        self.assertEqual(close.reason, 'STOP_LOSS')
        self.assertIsNone(m.advance(self.frame(2, '110', '110')))
        self.fill(m, close, price='98', now=2)
        self.assertIsNone(m.advance(self.frame(120)))
        self.assertEqual(m.position, 0)
        self.assertTrue(m.halted)

    def test_partial_exit_stays_sticky_after_price_recovery(self):
        m = self.model()
        self.fill(m, m.advance(self.frame()))
        p = m.advance(self.frame(5, '98', '98'))
        self.fill(m, p, price='98', quantity=D('300'), now=5)
        next_close = m.advance(self.frame(6, '101', '101'))
        self.assertEqual(next_close.quantity, D('700'))
        self.assertEqual(next_close.reason, 'STOP_LOSS')
        self.assertTrue(next_close.reduce_only)

    def test_drawdown_uses_peak_current_equity_and_halts(self):
        m = self.model(max_drawdown_fraction=D('.1'))
        self.fill(m, m.advance(self.frame()))
        self.assertIsNone(m.advance(self.frame(1, equity='11000')))
        p = m.advance(self.frame(2, equity='9900'))
        self.assertEqual(p.reason, 'MAX_DRAWDOWN')
        self.assertTrue(p.reduce_only)

    def test_stop_loss_can_exit_when_equity_read_is_unavailable(self):
        m = self.model()
        self.fill(m, m.advance(self.frame()))
        m.entries_blocked = True
        p = m.advance(self.frame(1, '98', '98', equity=None))
        self.assertTrue(p.reduce_only)

    def test_low_balance_prevents_entry(self):
        m = self.model(minimum_account_balance=D('10001'))
        self.assertIsNone(m.advance(self.frame()))
        self.assertEqual(m.events[-1][1]['reason'], 'MINIMUM_ACCOUNT_BALANCE')

    def test_low_balance_does_not_block_exit(self):
        m = self.model(minimum_account_balance=D('9999'), max_drawdown_fraction=D('.9'))
        self.fill(m, m.advance(self.frame()))
        p = m.advance(self.frame(1, '98', '98', '9998'))
        self.assertTrue(p.reduce_only)

    def test_risk_during_partial_open_requests_cancel_and_waits(self):
        m = self.model()
        p = m.advance(self.frame())
        self.fill(m, p, quantity=D('300'), terminal=False)
        self.assertIsNone(m.advance(self.frame(1, '98', '98')))
        self.assertTrue(m.cancel_open_requested)
        # Fill arriving before cancel confirmation is still real exposure.
        m.fill(p.key, 'late-before-ack', D('100'), D('98'), D('.1'), 2)
        m.terminal(p.key, 'canceled')
        close = m.advance(self.frame(3, '100', '100'))
        self.assertEqual(close.quantity, D('400'))
        self.assertTrue(close.reduce_only)

    def test_rejected_open_does_not_advance_layer_or_position(self):
        m = self.model()
        p = m.advance(self.frame())
        m.entries_blocked = True
        m.terminal(p.key, 'denied')
        self.assertEqual(m.layers_filled, 0)
        self.assertEqual(m.position, 0)
        self.assertIsNone(m.advance(self.frame(5)))

    def test_funding_is_deduplicated_and_net_fee_not_double_counted(self):
        m = self.model()
        self.fill(m, m.advance(self.frame()), fee='.5')
        m.apply_funding('funding-1', D('2'))
        m.apply_funding('funding-1', D('2'))
        self.assertEqual(m.cycle_funding, 2)
        # Expected simulated close: 99.95, gross -0.5, exit fee 0.49975.
        self.assertEqual(m.net_pnl(self.frame()), D('.50025'))

    def test_late_fill_after_terminal_is_recorded_and_halts(self):
        m = self.model()
        p = m.advance(self.frame())
        m.terminal(p.key, 'canceled')
        m.fill(p.key, 'late', D('10'), D('100'), D('.01'), 1)
        self.assertEqual(m.position, D('10'))
        self.assertTrue(m.halted)

    def test_reconciliation_mismatch_halts(self):
        m = self.model()
        self.assertFalse(m.reconcile(D('1')))
        self.assertTrue(m.halted)

    def test_timeout_closes_actual_position(self):
        m = self.model(max_hold_seconds=5)
        self.fill(m, m.advance(self.frame()), quantity=D('250'))
        p = m.advance(self.frame(5))
        self.assertTrue(p.reduce_only)
        self.assertEqual(p.quantity, D('250'))
        self.assertEqual(p.reason, 'MAX_HOLD_TIME')

    def test_short_loss_buys_to_close_without_reverse(self):
        if self.mode == 'dca':
            with self.assertRaises(ValueError):
                self.model(initial_direction='SHORT')
            return
        m = self.model(initial_direction='SHORT')
        first = m.advance(self.frame())
        self.assertFalse(first.buy)
        self.fill(m, first)
        close = m.advance(self.frame(1, '102', '102'))
        self.assertTrue(close.buy)
        self.assertTrue(close.reduce_only)
        self.fill(m, close, price='102', now=1)
        self.assertEqual(m.position, 0)

    def test_strategy_specific_progression(self):
        m = self.model(stop_loss_fraction=D('.2'), take_profit_fraction=D('.2'))
        first = m.advance(self.frame())
        self.fill(m, first)
        if self.mode == 'grid':
            p = m.advance(self.frame(60, '100.2', '100.2'))
            self.assertTrue(p.reduce_only)
            self.assertLessEqual(p.quantity, m.position)
        elif self.mode == 'martingale':
            p = m.advance(self.frame(60, '99.9', '99.9'))
            self.assertEqual(p.target_notional, D('2000'))
            self.assertFalse(p.reduce_only)
            self.fill(m, p, price='99.9', now=60)
            third = m.advance(self.frame(120, '99.8', '99.8'))
            self.assertEqual(third.target_notional, D('4000'))
        else:
            p = m.advance(self.frame(600))
            self.assertEqual(p.target_notional, D('1000'))
            self.assertEqual(len(m.orders), 2)  # No catch-up of skipped intervals.

    def test_invalid_rules_and_fractions(self):
        with self.assertRaises(ValueError):
            Rules(D('0'), D('1'))
        with self.assertRaises(ValueError):
            Rules(D('NaN'), D('1'))
        with self.assertRaises(ValueError):
            self.model(stop_loss_fraction=D('0'))


if __name__ == '__main__':
    unittest.main()
