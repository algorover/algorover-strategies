"""EP-352: a residual below the venue minimum is not resent as a maker exit every minute."""
import unittest
from types import SimpleNamespace as NS

from algorover_backtest_core.runtime_events import decode_runtime_event, encode_order_sizing_rejection
from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.currencies import ETH, SOL, USDC
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, StrategyId, Symbol, TraderId
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Money, Price, Quantity

from strategies.ar_mb_rank_reconvergence_basket import strategy as module
from strategies.ar_mb_rank_reconvergence_basket.strategy import AssetState, RankReconvergenceBasket

SECOND_NS = 1_000_000_000
START_NS = 1_700_000_000 * SECOND_NS


def perp(symbol, venue, base, size_step, min_quantity):
    """Lighter perpetual rules with a 10 USDC minimum notional."""
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(f"{symbol}-PERP.{venue}"), raw_symbol=Symbol(symbol),
        base_currency=base, quote_currency=USDC, settlement_currency=USDC, is_inverse=False,
        price_precision=2, size_precision=len(size_step.split(".")[1]), price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str(size_step), ts_event=0, ts_init=0,
        min_quantity=Quantity.from_str(min_quantity), min_notional=Money(10, USDC))


class Harness:
    """Runs the strategy's maker drain against an in-memory cache with two synchronized legs."""
    _close_pair = RankReconvergenceBasket._close_pair
    _close_maker_inventory = RankReconvergenceBasket._close_maker_inventory

    def __init__(self, venue, eth_residual):
        self.clock = TestClock()
        self.clock.set_time(START_NS)
        self.order_factory = OrderFactory(TraderId("TESTER-001"), StrategyId("S-001"), self.clock)
        self.assets = {}
        for instrument, mark in ((perp("ETH", venue, ETH, "0.0001", "0.0050"), 2061.66),
                                 (perp("SOL", venue, SOL, "0.001", "0.050"), 83.13)):
            self.assets[str(instrument.id)] = AssetState(
                instrument_id=instrument.id, bar_type=BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL"),
                instrument=instrument, mark=mark)
        self.eth = next(iter(self.assets.values()))
        self.positions = {self.eth.instrument_id: NS(quantity=Quantity.from_str(eth_residual), entry=OrderSide.BUY)}
        self.open_orders, self.submitted, self.canceled = [], [], []
        self.phase, self.faulted, self.armed = "CLOSING", False, False

    def _position(self, state):
        return self.positions.get(state.instrument_id)

    def _orders(self, state):
        return [o for o in self.open_orders if o.instrument_id == state.instrument_id]

    def submit_order(self, order):
        self.submitted.append(order)
        self.open_orders.append(order)

    def cancel_order(self, order):
        self.canceled.append(order)

    def drain_at(self, *seconds):
        """Re-run the close with synchronized marks at each offset, as the ticket's 60/61/120/121/180 s calls."""
        for offset in seconds:
            now = START_NS + offset * SECOND_NS
            self.clock.set_time(now)
            for state in self.assets.values():
                state.last_ts = now
            self._close_pair()


class ResidualMakerExitTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        original = module.emit_order_sizing_rejection

        def capture(**fields):
            self.events.append(decode_runtime_event(encode_order_sizing_rejection(**fields)))

        module.emit_order_sizing_rejection = capture
        self.addCleanup(setattr, module, "emit_order_sizing_rejection", original)

    def test_unclosable_residual_elsewhere_is_reported_once_and_never_submitted(self):
        owner = Harness("BINANCE", "0.0001")
        owner.drain_at(60, 61, 120, 121, 180)
        self.assertEqual((owner.submitted, owner.canceled), ([], []))
        self.assertEqual(owner.phase, "CLOSING")
        self.assertTrue(owner.faulted)
        self.assertEqual(len(self.events), 1)
        event = self.events[0]
        self.assertEqual((event["event"], event["level"], event["error"]["code"]),
                         ("order_sizing.rejected", "WARNING", "order_size_below_minimum"))
        self.assertEqual((event["error"]["effect"], event["error"]["retry_safe"], event["error"]["recovery"]),
                         ("known_no_effect", False, "correct_input"))
        self.assertEqual(event["instrument_id"], "ETH-PERP.BINANCE")
        self.assertEqual(event["context"]["position_quantity"], 0.0001)

    def test_lighter_residual_rests_one_oversized_maker_exit_without_churn(self):
        owner = Harness("LIGHTER", "0.0001")
        owner.drain_at(60, 61, 120, 121, 180)
        self.assertEqual(len(owner.submitted), 1)
        order = owner.submitted[0]
        self.assertEqual((order.side, order.is_post_only, order.is_reduce_only), (OrderSide.SELL, True, True))
        # max(0.0050 ETH, 10 USDC * 1.05 / quote) rounded up to the 0.0001 step.
        self.assertEqual(order.quantity, Quantity.from_str("0.0051"))
        self.assertGreater(float(order.price), owner.eth.mark)
        # The resting order exceeds the residual but is ours, so it is not cancelled as unsafe.
        self.assertEqual((owner.canceled, self.events), ([], []))
        self.assertFalse(owner.faulted)

    def test_residual_becoming_tradable_resumes_a_normal_exit(self):
        owner = Harness("BINANCE", "0.0001")
        owner.drain_at(60)
        owner.positions[owner.eth.instrument_id].quantity = Quantity.from_str("0.0100")
        owner.drain_at(120)
        self.assertEqual(len(owner.submitted), 1)
        self.assertEqual(owner.submitted[0].quantity, Quantity.from_str("0.0100"))
        self.assertEqual(len(self.events), 1)
        self.assertEqual(owner.unclosable_exits, {})

    def test_tradable_inventory_keeps_the_actual_quantity(self):
        for venue in ("LIGHTER", "BINANCE"):
            with self.subTest(venue=venue):
                owner = Harness(venue, "0.0100")
                owner.drain_at(60)
                self.assertEqual([o.quantity for o in owner.submitted], [Quantity.from_str("0.0100")])
                self.assertEqual(owner.maker_reduce_oversize, {})

    def test_foreign_order_larger_than_the_position_is_still_cancelled(self):
        owner = Harness("LIGHTER", "0.0001")
        foreign = owner.order_factory.limit(
            instrument_id=owner.eth.instrument_id, order_side=OrderSide.SELL, quantity=Quantity.from_str("0.0051"),
            price=Price.from_str("2070.00"), post_only=True, reduce_only=True)
        owner.open_orders.append(foreign)
        owner.drain_at(60)
        self.assertEqual(owner.canceled, [foreign])
        self.assertEqual(owner.submitted, [])


if __name__ == "__main__":
    unittest.main()
