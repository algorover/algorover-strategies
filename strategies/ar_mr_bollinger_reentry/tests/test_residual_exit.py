"""EP-351: a residual below the venue minimum is not resent on every signal bar."""
import unittest
from types import SimpleNamespace as NS

from algorover_backtest_core.runtime_events import decode_runtime_event, encode_order_sizing_rejection
from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.currencies import SOL, USDC
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId, StrategyId, Symbol, TraderId
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Money, Price, Quantity

from strategies.ar_mr_bollinger_reentry import strategy as module
from strategies.ar_mr_bollinger_reentry.strategy import ArMrBollingerReentry, plan_exit_quantity


def sol_perp(venue):
    """Lighter SOL perpetual rules: 0.050 SOL and 10 USDC minimums."""
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(f"SOL-PERP.{venue}"), raw_symbol=Symbol("SOL"),
        base_currency=SOL, quote_currency=USDC, settlement_currency=USDC, is_inverse=False,
        price_precision=3, size_precision=3, price_increment=Price.from_str("0.001"),
        size_increment=Quantity.from_str("0.001"), ts_event=0, ts_init=0,
        min_quantity=Quantity.from_str("0.050"), min_notional=Money(10, USDC))


class Harness:
    """Runs the strategy's exit methods against an in-memory cache."""
    _close = ArMrBollingerReentry._close
    _close_positions = ArMrBollingerReentry._close_positions
    _exit_quantity = ArMrBollingerReentry._exit_quantity
    _pending = ArMrBollingerReentry._pending

    def __init__(self, venue, quantity):
        self.instrument = sol_perp(venue)
        self.config = NS(instrument_id=self.instrument.id)
        self.order_factory = OrderFactory(TraderId("TESTER-001"), StrategyId("S-001"), TestClock())
        self.position = NS(quantity=Quantity.from_str(quantity), avg_px_open=83.0, is_long=True)
        self.submitted, self.closed_all, self.events = [], 0, []
        self._exit_pending = self._opening_pending = self._draining_exit = self._cancel_retry = False
        self._last_close = 83.0
        self._unclosable_exit = None

    def _positions(self):
        return [self.position] if self.position.quantity > 0 else []

    def _working_orders(self):
        # A submitted exit stays in flight until the test settles it.
        return bool(self.submitted)

    def submit_order(self, order, position_id=None):
        assert position_id is None
        self.submitted.append(order)

    def close_all_positions(self, instrument_id, reduce_only):
        assert reduce_only
        self.closed_all += 1

    def cancel_all_orders(self, instrument_id):
        pass

    def signal_bars(self, count):
        for _ in range(count):
            self._close()


class ResidualExitTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        original = module.emit_order_sizing_rejection

        def capture(**fields):
            self.events.append(decode_runtime_event(encode_order_sizing_rejection(**fields)))

        module.emit_order_sizing_rejection = capture
        self.addCleanup(setattr, module, "emit_order_sizing_rejection", original)

    def test_lighter_residual_is_closed_by_one_oversized_reduce_only_order(self):
        owner = Harness("LIGHTER", "0.001")
        owner.signal_bars(3)
        self.assertEqual(len(owner.submitted), 1)
        order = owner.submitted[0]
        self.assertEqual((order.order_type, order.side, order.is_reduce_only), (OrderType.MARKET, OrderSide.SELL, True))
        # max(0.050 SOL, 10 USDC * 1.05 / 83) rounded up to the 0.001 step.
        self.assertEqual(order.quantity, Quantity.from_str("0.127"))
        self.assertEqual((owner.closed_all, self.events), (0, []))

    def test_unclosable_residual_elsewhere_is_reported_once_and_not_resent(self):
        owner = Harness("BINANCE", "0.001")
        owner.signal_bars(3)
        self.assertEqual((owner.submitted, owner.closed_all), ([], 0))
        self.assertTrue(owner._exit_pending)
        self.assertEqual(len(self.events), 1)
        event = self.events[0]
        self.assertEqual((event["event"], event["level"], event["stage"]), ("order_sizing.rejected", "WARNING", "sizing"))
        self.assertEqual(event["error"]["code"], "order_size_below_minimum")
        self.assertEqual((event["error"]["effect"], event["error"]["retry_safe"], event["error"]["recovery"]),
                         ("known_no_effect", False, "correct_input"))
        self.assertEqual(event["context"]["position_quantity"], 0.001)
        self.assertIs(event["context"]["reduce_only"], True)

    def test_unclosable_residual_resumes_when_the_position_becomes_tradable(self):
        owner = Harness("BINANCE", "0.001")
        owner.signal_bars(2)
        owner.position.quantity = Quantity.from_str("0.200")
        owner.signal_bars(1)
        self.assertEqual((owner.closed_all, len(self.events)), (1, 1))
        self.assertIsNone(owner._unclosable_exit)

    def test_changed_residual_is_reported_again(self):
        owner = Harness("BINANCE", "0.001")
        owner.signal_bars(1)
        owner.position.quantity = Quantity.from_str("0.002")
        owner.signal_bars(2)
        self.assertEqual([e["context"]["position_quantity"] for e in self.events], [0.001, 0.002])

    def test_tradable_position_keeps_the_close_all_path(self):
        for venue in ("LIGHTER", "BINANCE"):
            with self.subTest(venue=venue):
                owner = Harness(venue, "0.200")
                owner.signal_bars(1)
                self.assertEqual((owner.closed_all, owner.submitted, self.events), (1, [], []))


class PlanExitQuantityTests(unittest.TestCase):
    rules = dict(price=83.0, size_increment=0.001, min_quantity=0.05, min_notional=10.0)

    def test_tradable_quantity_is_unchanged(self):
        self.assertEqual(plan_exit_quantity(quantity=0.2, venue="LIGHTER", **self.rules), (0.2, None))

    def test_quantity_floor_applies_when_notional_is_already_met(self):
        quantity, error = plan_exit_quantity(quantity=0.001, venue="LIGHTER", **{**self.rules, "price": 1000.0})
        self.assertIsNone(error)
        self.assertAlmostEqual(quantity, 0.05)

    def test_sub_step_residual_on_lighter_is_oversized(self):
        quantity, error = plan_exit_quantity(quantity=0.0, venue="LIGHTER", **self.rules)
        self.assertIsNone(error)
        self.assertAlmostEqual(quantity, 0.127)

    def test_residual_elsewhere_returns_the_typed_minimum_error(self):
        quantity, error = plan_exit_quantity(quantity=0.001, venue="BINANCE", **self.rules)
        self.assertIsNone(quantity)
        self.assertEqual(error.code.value, "ORDER_SIZE_BELOW_MINIMUM")

    def test_invalid_price_is_not_oversized(self):
        quantity, error = plan_exit_quantity(quantity=0.001, venue="LIGHTER", **{**self.rules, "price": 0.0})
        self.assertIsNone(quantity)
        self.assertEqual(error.code.value, "ORDER_SIZING_INVALID_PRICE")


if __name__ == "__main__":
    unittest.main()
