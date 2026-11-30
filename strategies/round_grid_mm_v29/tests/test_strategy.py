import json
import unittest
from collections import deque
from decimal import Decimal
from math import sqrt
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.round_grid_mm_v29 import RoundGridMmV29, RoundGridMmV29Config
from strategies.round_grid_mm_v29.strategy import (
    NS_PER_MINUTE,
    TP_ASK,
    TP_BID,
    TP_VOL_MIN_RETURNS,
    TpBook,
    directional_notional_caps,
    log_grid_targets,
    tp_target_price,
    volatility_tp_distance_bps,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def config(**overrides):
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "leverage": 5.0,
        "order_fraction": 0.0025,
        "max_total_exposure_fraction": 16.0,
        "max_equivalent_leverage": 80.0,
        "manage_stop": False,
    }
    values.update(overrides)
    return RoundGridMmV29Config(**values)


class RoundGridMmV32CompatibilityTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(RoundGridMmV29Config, "json"), "Native config serialization required")
    def test_default_preset_deserializes_and_constructs(self) -> None:
        preset_path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        strategy_values = json.loads(preset_path.read_text())["strategy"]
        from algorover_backtest_core.discovery import resolve_strategy
        from algorover_backtest_core.presets import resolve_strategy_parameters

        descriptor = resolve_strategy("round_grid_mm_v29", strategies_root=preset_path.parents[2])
        parameters = resolve_strategy_parameters(descriptor, strategy_values)
        self.assertNotIn("is_backtest", parameters)
        self.assertIs(strategy_values["is_backtest"], False)
        parsed = RoundGridMmV29Config.parse(json.dumps(parameters).encode())
        strategy = RoundGridMmV29(parsed)
        self.assertFalse(strategy.config.manage_stop)

    def test_monetary_values_match_latest_v32_reference(self) -> None:
        strategy = RoundGridMmV29(config())
        self.assertEqual(strategy.config.initial_capital, 100_000.0)
        self.assertEqual(
            strategy.config.initial_capital
            * strategy.config.leverage
            * strategy.config.order_fraction,
            1_250.0,
        )
        self.assertEqual(
            strategy._directional_notional_caps(),
            (70_000.0, 70_000.0, 100_000.0, 100_000.0),
        )

    def test_configured_capital_scales_order_and_directional_caps(self) -> None:
        strategy = RoundGridMmV29(config(initial_capital=5000.0))
        self.assertEqual(strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction, 62.5)
        self.assertEqual(strategy._directional_notional_caps(), (3500.0, 3500.0, 5000.0, 5000.0))

    def test_shared_gate_does_not_preempt_rust_caps_at_five_thousand_equity(self) -> None:
        strategy = RoundGridMmV29(config())
        self.assertEqual(strategy.config.max_equivalent_leverage * 5_000.0, 400_000.0)
        self.assertEqual(
            strategy.config.max_total_exposure_fraction
            * strategy.config.leverage
            * 5_000.0,
            400_000.0,
        )
        # The largest valid Rust-style gross commitment is approximately
        # abs(position) + buy leaves + sell leaves = 0.1M + 0 + 0.2M.
        self.assertGreater(400_000.0, 300_000.0 + 1250.0)

    def test_directional_caps_scale_from_configured_capital(self) -> None:
        self.assertEqual(
            directional_notional_caps(
                100_000.0,
                grid_long_multiple=0.7,
                grid_short_multiple=0.7,
                total_long_multiple=1.0,
                total_short_multiple=1.0,
            ),
            (70_000.0, 70_000.0, 100_000.0, 100_000.0),
        )

    def test_grid_admission_matches_rust_two_projection_boundary(self) -> None:
        strategy = RoundGridMmV29(config())
        strategy.instrument = SimpleNamespace(multiplier=1.0)
        mid = 100.0
        with (
            patch.object(RoundGridMmV29, "_position_quantity", return_value=699.0),
            patch.object(
                RoundGridMmV29,
                "_opening_leaves",
                side_effect=lambda side, grid_only: 0.0,
            ),
        ):
            self.assertTrue(strategy._directional_capacity_allows("grid_bid", mid, 1.0))
            self.assertFalse(strategy._directional_capacity_allows("grid_bid", mid, 2.0))

        # Grid capacity can remain while the wider TP-inclusive projection is
        # already full because existing non-grid buy leaves consume it.
        with (
            patch.object(RoundGridMmV29, "_position_quantity", return_value=600.0),
            patch.object(
                RoundGridMmV29,
                "_opening_leaves",
                side_effect=lambda side, grid_only: 0.0 if grid_only else 400.0,
            ),
        ):
            self.assertFalse(strategy._directional_capacity_allows("grid_bid", mid, 1.0))

    def test_log_grid_has_stable_25_bps_geometry(self) -> None:
        bids, asks = log_grid_targets(
            best_bid=49_999.0,
            best_ask=50_001.0,
            price_increment=0.1,
            step_bps=25.0,
            count=2,
            blocked_bid_sources=set(),
            blocked_ask_sources=set(),
            existing_bid_sources=set(),
            existing_ask_sources=set(),
        )
        self.assertEqual(len(bids), 2)
        self.assertEqual(len(asks), 2)
        self.assertLessEqual(bids[0], 49_999.0)
        self.assertGreaterEqual(asks[0], 50_001.0)
        self.assertAlmostEqual(bids[0] / bids[1], 1.0025, places=5)
        self.assertAlmostEqual(asks[1] / asks[0], 1.0025, places=5)

    def test_log_grid_blocks_source_until_tp_is_consumed(self) -> None:
        kwargs = dict(
            best_bid=49_999.0,
            best_ask=50_001.0,
            price_increment=0.1,
            step_bps=25.0,
            count=2,
            blocked_ask_sources=set(),
            existing_bid_sources=set(),
            existing_ask_sources=set(),
        )
        initial, _ = log_grid_targets(blocked_bid_sources=set(), **kwargs)
        blocked, _ = log_grid_targets(blocked_bid_sources={initial[0]}, **kwargs)
        self.assertNotIn(initial[0], blocked)

    def test_tp_defaults_to_one_grid_step_and_rounds_outward(self) -> None:
        self.assertEqual(
            volatility_tp_distance_bps(
                [],
                grid_step_bps=25.0,
                multiplier=0.6,
                min_grid_steps=0.1,
                max_grid_steps=5.0,
            ),
            25.0,
        )
        ask = tp_target_price(
            kind=TP_ASK,
            fill_price=50_000.0,
            distance_bps=25.0,
            price_increment=0.1,
        )
        bid = tp_target_price(
            kind=TP_BID,
            fill_price=50_000.0,
            distance_bps=25.0,
            price_increment=0.1,
        )
        self.assertEqual(ask, 50_125.0)
        self.assertEqual(bid, 49_875.3)

    def test_tp_distance_scales_smoothly_and_clamps(self) -> None:
        def returns_for(volatility_bps):
            one_minute = volatility_bps / (sqrt(60.0) * 10_000.0)
            return deque(
                one_minute if index % 2 == 0 else -one_minute
                for index in range(TP_VOL_MIN_RETURNS)
            )

        common = dict(
            grid_step_bps=25.0,
            multiplier=0.6,
            min_grid_steps=0.1,
            max_grid_steps=5.0,
        )
        self.assertAlmostEqual(volatility_tp_distance_bps(returns_for(40.0), **common), 24.0)
        self.assertAlmostEqual(volatility_tp_distance_bps(returns_for(1.0), **common), 2.5)
        self.assertAlmostEqual(volatility_tp_distance_bps(returns_for(1_000.0), **common), 125.0)

    def test_volatility_uses_consecutive_completed_minutes_and_resets_on_gap(self) -> None:
        strategy = RoundGridMmV29(config())
        for minute in range(122):
            mid = 50_000.0 if minute % 2 == 0 else 50_001.0
            strategy._observe_volatility_mid(minute * NS_PER_MINUTE, mid)
        self.assertEqual(len(strategy._vol_returns_1m), TP_VOL_MIN_RETURNS)
        strategy._observe_volatility_mid(500 * NS_PER_MINUTE, 50_000.0)
        self.assertEqual(len(strategy._vol_returns_1m), 0)

    def test_tp_book_consumes_only_the_filled_source_order(self) -> None:
        book = TpBook()
        first = (TP_ASK, 105.0, 100.0)
        second = (TP_ASK, 110.0, 105.0)
        book.add(*first, Decimal("2"))
        book.add(*second, Decimal("3"))
        book.consume_key(first, Decimal("0.75"))
        self.assertEqual(book.quantity_for(first), Decimal("1.25"))
        self.assertEqual(book.quantity_for(second), Decimal("3"))

    def test_accepted_tp_keeps_price_and_only_grows_quantity(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        order_id = ClientOrderId("O-TP")
        existing = SimpleNamespace(
            is_closed=False,
            is_inflight=False,
            is_pending_update=False,
            is_pending_cancel=False,
            price=Price.from_str("105.00"),
            leaves_qty=Quantity.from_str("1.0000"),
            filled_qty=Quantity.from_str("0.5000"),
        )
        fake = SimpleNamespace(
            instrument=SimpleNamespace(make_price=lambda value: Price.from_str(f"{value:.2f}")),
            _tp_orders={key: order_id},
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            cache=SimpleNamespace(order=lambda _: existing),
            _available_total_quantity=lambda *args, **kwargs: 2.0,
            _validated_tp_quantity=lambda desired, price: Quantity.from_str(str(desired)),
            modify_order=MagicMock(),
            cancel_order=MagicMock(),
            _submit_tp_order=MagicMock(),
            _detach_tp_order=MagicMock(),
        )
        fake.instrument.make_qty = lambda value, round_down=True: Quantity.from_str(str(value))
        with patch("strategies.round_grid_mm_v29.strategy.approve_tp", return_value=True):
            RoundGridMmV29._maintain_tp_order(fake, key, 106.0, 107.0, 106.5)
        fake.modify_order.assert_called_once()
        self.assertEqual(fake.modify_order.call_args.kwargs["price"], Price.from_str("105.00"))
        self.assertEqual(fake.modify_order.call_args.kwargs["quantity"], Quantity.from_str("2.5000"))

    def test_tp_does_not_modify_before_initial_acceptance(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        order_id = ClientOrderId("O-TP-INFLIGHT")
        existing = SimpleNamespace(
            is_closed=False,
            is_inflight=True,
            is_pending_update=False,
            is_pending_cancel=False,
            price=Price.from_str("106.00"),
            leaves_qty=Quantity.from_str("1.0000"),
            filled_qty=Quantity.from_str("0.0000"),
        )
        fake = SimpleNamespace(
            instrument=SimpleNamespace(make_price=lambda value: Price.from_str(f"{value:.2f}")),
            _tp_orders={key: order_id},
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            cache=SimpleNamespace(order=lambda _: existing),
            _available_total_quantity=lambda *args, **kwargs: 2.0,
            _validated_tp_quantity=lambda desired, price: Quantity.from_str(str(desired)),
            modify_order=MagicMock(),
            cancel_order=MagicMock(),
            _submit_tp_order=MagicMock(),
            _detach_tp_order=MagicMock(),
        )
        RoundGridMmV29._maintain_tp_order(fake, key, 105.0, 107.0, 106.0)
        fake.modify_order.assert_not_called()
        fake.cancel_order.assert_not_called()

    def test_post_only_retry_uses_fresh_maker_safe_bbo(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        submitted = []
        fake = SimpleNamespace(
            instrument=SimpleNamespace(make_price=lambda value: Price.from_str(f"{value:.2f}")),
            _tp_orders={},
            _tp_book=book,
            _tp_retry_at_bbo={key},
            _tp_retry_blocked=set(),
            cache=SimpleNamespace(order=lambda _: None),
            _available_total_quantity=lambda *args, **kwargs: 2.0,
            _validated_tp_quantity=lambda desired, price: Quantity.from_str(str(desired)),
            _submit_tp_order=lambda tp_key, price, quantity: submitted.append(
                (tp_key, price, quantity),
            ),
            _detach_tp_order=MagicMock(),
        )
        RoundGridMmV29._maintain_tp_order(fake, key, 109.0, 110.0, 109.5)
        self.assertEqual(len(submitted), 1)
        self.assertEqual(submitted[0][0], key)
        self.assertEqual(submitted[0][1], Price.from_str("110.00"))

    def test_buy_tp_retry_uses_lower_of_target_and_fresh_best_bid(self) -> None:
        key = (TP_BID, 95.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        submitted = []
        fake = SimpleNamespace(
            instrument=SimpleNamespace(make_price=lambda value: Price.from_str(f"{value:.2f}")),
            _tp_orders={},
            _tp_book=book,
            _tp_retry_at_bbo={key},
            _tp_retry_blocked=set(),
            cache=SimpleNamespace(order=lambda _: None),
            _available_total_quantity=lambda *args, **kwargs: 2.0,
            _validated_tp_quantity=lambda desired, price: Quantity.from_str(str(desired)),
            _submit_tp_order=lambda tp_key, price, quantity: submitted.append(
                (tp_key, price, quantity),
            ),
            _detach_tp_order=MagicMock(),
        )
        RoundGridMmV29._maintain_tp_order(fake, key, 90.0, 91.0, 90.5)
        self.assertEqual(submitted[0][1], Price.from_str("90.00"))

        submitted.clear()
        RoundGridMmV29._maintain_tp_order(fake, key, 96.0, 97.0, 96.5)
        self.assertEqual(submitted[0][1], Price.from_str("95.00"))

    def test_post_only_rejection_marks_only_that_tp_for_bbo_retry(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        fake = SimpleNamespace(
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            _on_order_terminal=lambda _: key,
            log=SimpleNamespace(error=MagicMock()),
        )
        event = SimpleNamespace(
            client_order_id=ClientOrderId("O-TP-REJECTED"),
            due_post_only=True,
            reason="POST_ONLY_REJECT",
        )
        RoundGridMmV29.on_order_rejected(fake, event)
        self.assertEqual(fake._tp_retry_at_bbo, {key})
        self.assertEqual(fake._tp_retry_blocked, set())
        fake.log.error.assert_not_called()

    def test_local_denial_releases_tp_for_original_target_retry(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        fake = SimpleNamespace(
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            _on_order_terminal=lambda _: key,
            log=SimpleNamespace(warning=MagicMock()),
        )
        event = SimpleNamespace(
            client_order_id=ClientOrderId("O-TP-DENIED"),
            reason="LOCAL_RISK",
        )
        RoundGridMmV29.on_order_denied(fake, event)
        self.assertEqual(fake._tp_retry_at_bbo, set())
        self.assertEqual(fake._tp_retry_blocked, set())
        fake.log.warning.assert_called_once()

    def test_non_post_only_rejection_blocks_blind_retry(self) -> None:
        key = (TP_ASK, 105.0, 100.0)
        book = TpBook()
        book.add(*key, Decimal("2"))
        fake = SimpleNamespace(
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            _on_order_terminal=lambda _: key,
            log=SimpleNamespace(error=MagicMock()),
        )
        event = SimpleNamespace(
            client_order_id=ClientOrderId("O-TP-MARGIN-REJECTED"),
            due_post_only=False,
            reason="INSUFFICIENT_MARGIN",
        )
        RoundGridMmV29.on_order_rejected(fake, event)
        self.assertEqual(fake._tp_retry_at_bbo, set())
        self.assertEqual(fake._tp_retry_blocked, {key})
        fake.log.error.assert_called_once()

    def test_multiple_sources_remain_multiple_tp_orders(self) -> None:
        first = (TP_ASK, 105.0, 100.0)
        second = (TP_ASK, 110.0, 101.0)
        book = TpBook()
        book.add(*first, Decimal("1"))
        book.add(*second, Decimal("2"))
        visited = []
        fake = SimpleNamespace(
            _tp_book=book,
            _tp_retry_at_bbo=set(),
            _tp_retry_blocked=set(),
            _maintain_tp_order=lambda key, *args: visited.append(key),
        )
        RoundGridMmV29._maintain_tp_orders(fake, 104.0, 105.0, 104.5)
        self.assertEqual(set(visited), {first, second})

    def test_live_order_scans_accept_nautilus_reduce_only_property(self) -> None:
        strategy = RoundGridMmV29(config())
        strategy.instrument = SimpleNamespace(multiplier=1.0)
        opening = SimpleNamespace(
            is_reduce_only=False,
            side=OrderSide.BUY,
            client_order_id=ClientOrderId("O-opening"),
            leaves_qty=SimpleNamespace(as_double=lambda: 1.0),
            price=SimpleNamespace(as_double=lambda: 100.0),
        )
        closing = SimpleNamespace(
            is_reduce_only=True,
            side=OrderSide.BUY,
            client_order_id=ClientOrderId("O-closing"),
            leaves_qty=SimpleNamespace(as_double=lambda: 7.0),
            price=SimpleNamespace(as_double=lambda: 100.0),
        )
        strategy._order_kind[str(opening.client_order_id)] = ("grid_bid", 100.0)
        with patch.object(RoundGridMmV29, "_live_orders", return_value=(opening, closing)):
            self.assertEqual(strategy._opening_leaves(OrderSide.BUY, grid_only=True), 1.0)
            self.assertEqual(strategy._reserved_opening_notional(), 100.0)

    def test_breakout_and_aggregate_executor_are_absent(self) -> None:
        package = Path(__file__).resolve().parents[1]
        executable = (package / "strategy.py").read_text()
        preset = (package / "configs" / "default.json").read_text()
        for forbidden in ("breakout", "_maintain_tp_executor", "eligible_quantity"):
            self.assertNotIn(forbidden, executable.lower())
            self.assertNotIn(forbidden, preset.lower())


if __name__ == "__main__":
    unittest.main()
