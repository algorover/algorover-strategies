import json
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.test_kit.providers import TestInstrumentProvider

from strategies.adaptive_bounds_grid_long import (
    AdaptiveBoundsGridLong,
    AdaptiveBoundsGridLongConfig,
    build_grid_lines,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AdaptiveBoundsGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=1 / 29,
        )
        strategy = AdaptiveBoundsGridLong(config)
        self.assertEqual(strategy.config.grid_qty, 30)
        self.assertAlmostEqual(strategy.config.order_fraction, 1 / 29)
        self.assertAlmostEqual(strategy.config.leverage, 1.0)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)
        self.assertEqual(strategy.config.max_hold_bars, 168)

    def test_build_grid_lines(self):
        lines = build_grid_lines(100.0, 5.0, 4)
        self.assertEqual(lines, [100.0, 105.0, 110.0, 115.0])

    def test_bounds_average(self):
        config = AdaptiveBoundsGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=1 / 29,
            bound_source="average",
            bound_lookback=5,
        )
        strategy = AdaptiveBoundsGridLong(config)
        strategy._closes.extend([100.0, 102.0, 104.0, 106.0, 108.0])
        upper, lower = strategy._bounds()
        avg = 104.0
        self.assertAlmostEqual(upper, avg * 1.1)
        self.assertAlmostEqual(lower, avg * 0.9)

    def test_grid_rebuild_smoke(self):
        config = AdaptiveBoundsGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=1 / 29,
            bound_lookback=5,
            grid_qty=4,
        )
        strategy = AdaptiveBoundsGridLong(config)
        for i in range(10):
            strategy._closes.append(100.0 + i)
        strategy._rebuild_grid()
        self.assertEqual(len(strategy._grid_lines), 4)

    def test_leg_sizing_reserves_batch_exposure_and_applies_leverage(self):
        config = AdaptiveBoundsGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            leverage=2,
            order_fraction=1 / 29,
        )
        strategy = AdaptiveBoundsGridLong(config)
        strategy.instrument = TestInstrumentProvider.btcusdt_perp_binance()
        one_leg = strategy._leg_qty(
            50_000,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        assert one_leg is not None
        actual_leg_notional = one_leg[2]

        accepted = strategy._leg_qty(
            50_000,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=actual_leg_notional * 28,
        )
        rejected = strategy._leg_qty(
            50_000,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=actual_leg_notional * 29,
        )

        self.assertIsNotNone(accepted)
        assert accepted is not None
        self.assertAlmostEqual(accepted[1], 200_000 / 29)
        self.assertIsNone(rejected)

    def test_reduce_legs_quantity_comes_from_live_net_position(self) -> None:
        strategy = AdaptiveBoundsGridLong(
            AdaptiveBoundsGridLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=1 / 29,
            ),
        )
        strategy.instrument = TestInstrumentProvider.btcusdt_perp_binance()
        portfolio = SimpleNamespace(
            net_position=lambda _instrument_id: 3.0,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            one = strategy._reduce_legs_quantity(exit_leg_count=1, active_leg_count=3)
            two = strategy._reduce_legs_quantity(exit_leg_count=2, active_leg_count=3)
            every = strategy._reduce_legs_quantity(exit_leg_count=3, active_leg_count=3)
        assert one is not None and two is not None and every is not None
        self.assertAlmostEqual(one.as_double(), 1.0)
        self.assertAlmostEqual(two.as_double(), 2.0)
        self.assertAlmostEqual(every.as_double(), 3.0)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AdaptiveBoundsGridLong(
            AdaptiveBoundsGridLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=1 / 29,
                bound_lookback=3,
                grid_qty=4,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._closes.extend([100.0, 101.0, 102.0])
        strategy._grid_lines = [90.0, 95.0, 100.0, 105.0]
        strategy._order_open = [True, False, False, False]
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        strategy._has_pending = lambda: False
        closed: list[tuple[object, dict[str, object]]] = []
        cancelled: list[object] = []
        buys: list[object] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        strategy._size_leg = lambda *args, **kwargs: buys.append((args, kwargs)) or None
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(94.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        # EP-633: state is kept until a flat account confirms the close.
        self.assertTrue(strategy._risk_exiting)
        self.assertEqual(strategy._entry_price, 100.0)
        self.assertTrue(strategy._order_open[0])
        self.assertEqual(buys, [])

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = AdaptiveBoundsGridLong(
            AdaptiveBoundsGridLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=1 / 29,
                bound_lookback=3,
                grid_qty=4,
                stop_loss_pct=50.0,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._closes.extend([100.0, 101.0, 102.0])
        strategy._grid_lines = [90.0, 95.0, 100.0, 105.0]
        strategy._order_open = [True, True, False, False]
        strategy._entry_price = 100.0
        strategy._hold_bars = 2
        strategy._has_pending = lambda: False
        closed: list[tuple[object, dict[str, object]]] = []
        cancelled: list[object] = []
        buys: list[object] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        strategy._size_leg = lambda *args, **kwargs: buys.append((args, kwargs)) or None
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        self.assertTrue(strategy._risk_exiting)
        self.assertEqual(sum(strategy._order_open), 2)
        self.assertEqual(buys, [])


def _grid_strategy(**overrides) -> AdaptiveBoundsGridLong:
    params = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "order_fraction": 1 / 29,
        "bound_lookback": 3,
        "grid_qty": 6,
        "stop_loss_pct": 50.0,
        "max_hold_bars": 100,
    }
    params.update(overrides)
    strategy = AdaptiveBoundsGridLong(AdaptiveBoundsGridLongConfig(**params))
    strategy.instrument = TestInstrumentProvider.btcusdt_perp_binance()
    strategy._closes.extend([100.0, 101.0, 102.0])
    strategy._grid_lines = [90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    strategy._rebuild_grid = lambda: None
    strategy._has_pending = lambda: False
    strategy._current_gross_exposure = lambda _price: 0.0
    return strategy


class _Orders:
    """Order factory, submit hook and cache stand-ins for one strategy."""

    def __init__(self, strategy: AdaptiveBoundsGridLong, *, open_ids: tuple[str, ...] = ()) -> None:
        self.submitted: list[SimpleNamespace] = []
        self.closed: set[str] = set()
        self.open_ids = set(open_ids)
        self.close_all: list[dict] = []
        self.cancel_all: int = 0
        strategy.submit_order = self.submitted.append
        strategy.close_all_positions = lambda _instrument_id, **kwargs: self.close_all.append(kwargs)
        strategy.cancel_all_orders = lambda _instrument_id: setattr(self, "cancel_all", self.cancel_all + 1)
        self.factory = SimpleNamespace(market=self._market)
        self.cache = SimpleNamespace(
            order=lambda client_order_id: SimpleNamespace(is_closed=str(client_order_id) in self.closed),
            orders_open=lambda **_kwargs: [SimpleNamespace(client_order_id=i) for i in sorted(self.open_ids)],
            orders_inflight=lambda **_kwargs: [],
        )

    def _market(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(client_order_id=f"O-{len(self.submitted) + 1}", **kwargs)


def _run_bar(
    strategy: AdaptiveBoundsGridLong,
    orders: _Orders,
    close: float,
    *,
    flat: bool = True,
    net: float = 0.0,
) -> None:
    portfolio = SimpleNamespace(
        is_net_long=lambda _instrument_id: not flat,
        is_flat=lambda _instrument_id: flat,
        net_position=lambda _instrument_id: 0.0 if flat else net,
    )
    with (
        patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio),
        patch.object(type(strategy), "order_factory", new_callable=PropertyMock, return_value=orders.factory),
        patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=orders.cache),
    ):
        strategy.on_bar(_bar(close, 0))


def _fill(strategy: AdaptiveBoundsGridLong, orders: _Orders, client_order_id: str, qty: str, *, closed: bool) -> None:
    if closed:
        orders.closed.add(client_order_id)
    with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=orders.cache):
        strategy.on_order_filled(SimpleNamespace(client_order_id=client_order_id, last_qty=Quantity.from_str(qty)))


class LegStateTests(unittest.TestCase):
    """EP-362: same-bar legs go out as one order and open only on fills."""

    def _sized(self, strategy: AdaptiveBoundsGridLong, qty: str = "0.010") -> None:
        strategy._size_leg = lambda *_args, **_kwargs: (Quantity.from_str(qty), 500.0)

    def test_legs_crossed_on_one_bar_submit_one_order_and_wait_for_fill(self) -> None:
        strategy = _grid_strategy()
        self._sized(strategy)
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 93.0)  # below lines 1..4 (index 5 is the top line, never bought)
        (order,) = orders.submitted
        self.assertEqual(str(order.quantity), "0.040")
        self.assertFalse(any(strategy._order_open))
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual([leg[0] for leg in strategy._pending_legs[order.client_order_id]["legs"]], [1, 2, 3, 4])

        _fill(strategy, orders, order.client_order_id, "0.040", closed=True)
        self.assertEqual(strategy._order_open, [False, True, True, True, True, False])
        self.assertEqual(strategy._entry_price, 93.0)
        self.assertEqual(strategy._pending_legs, {})

    def test_max_legs_per_cycle_caps_the_batch(self) -> None:
        strategy = _grid_strategy(max_legs_per_cycle=2)
        self._sized(strategy)
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 93.0)
        (order,) = orders.submitted
        self.assertEqual(str(order.quantity), "0.020")

    def test_partial_fill_opens_only_the_legs_it_covers(self) -> None:
        strategy = _grid_strategy()
        self._sized(strategy)
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 93.0)
        (order,) = orders.submitted
        _fill(strategy, orders, order.client_order_id, "0.015", closed=False)
        self.assertEqual(strategy._order_open, [False, True, True, False, False, False])
        strategy.on_order_canceled(SimpleNamespace(client_order_id=order.client_order_id))
        self.assertEqual(strategy._order_open, [False, True, True, False, False, False])
        self.assertEqual(strategy._pending_legs, {})

    def test_denied_order_opens_no_leg_and_legs_are_retried(self) -> None:
        strategy = _grid_strategy()
        self._sized(strategy)
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 93.0)
        (order,) = orders.submitted
        strategy.on_order_denied(SimpleNamespace(client_order_id=order.client_order_id))
        self.assertFalse(any(strategy._order_open))
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual(strategy._pending_legs, {})

        _run_bar(strategy, orders, 93.0)
        self.assertEqual(len(orders.submitted), 2)
        self.assertEqual(str(orders.submitted[1].quantity), "0.040")


class ExitStateTests(unittest.TestCase):
    """EP-633 / EP-635: exits are sized once per bar and close legs only on fills."""

    def _held(self, **overrides) -> AdaptiveBoundsGridLong:
        strategy = _grid_strategy(**overrides)
        strategy._size_leg = lambda *_args, **_kwargs: None
        strategy._order_open = [True, True, True, False, False, False]
        strategy._entry_price = 100.0
        return strategy

    def test_legs_exiting_on_one_bar_never_exceed_the_position(self) -> None:
        strategy = self._held()
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 106.0, flat=False, net=0.090)
        (order,) = orders.submitted
        self.assertEqual(order.order_side.name, "SELL")
        self.assertTrue(order.reduce_only)
        self.assertEqual(str(order.quantity), "0.090")
        # Nothing closes on submit.
        self.assertEqual(strategy._order_open[:3], [True, True, True])

        _fill(strategy, orders, order.client_order_id, "0.090", closed=True)
        self.assertFalse(any(strategy._order_open))
        self.assertEqual(strategy._pending_legs, {})

    def test_partial_leg_exit_takes_its_share_of_the_position(self) -> None:
        strategy = self._held()
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 101.0, flat=False, net=0.090)  # above lines 95 and 100 only
        (order,) = orders.submitted
        self.assertEqual(str(order.quantity), "0.060")
        _fill(strategy, orders, order.client_order_id, "0.030", closed=False)
        self.assertEqual(strategy._order_open[:3], [False, True, True])
        strategy.on_order_canceled(SimpleNamespace(client_order_id=order.client_order_id))
        self.assertEqual(strategy._order_open[:3], [False, True, True])
        self.assertEqual(strategy._pending_legs, {})

    def test_denied_exit_keeps_legs_and_is_retried(self) -> None:
        strategy = self._held()
        strategy._order_open = [True, False, False, False, False, False]
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 97.0, flat=False, net=0.090)
        (order,) = orders.submitted
        strategy.on_order_denied(SimpleNamespace(client_order_id=order.client_order_id))
        self.assertTrue(strategy._order_open[0])
        self.assertEqual(strategy._entry_price, 100.0)

        _run_bar(strategy, orders, 97.0, flat=False, net=0.090)
        self.assertEqual(len(orders.submitted), 2)
        self.assertEqual(str(orders.submitted[1].quantity), "0.090")
        self.assertTrue(orders.submitted[1].reduce_only)

    def test_denied_stop_exit_keeps_state_and_closes_again(self) -> None:
        strategy = self._held(stop_loss_pct=5.0)
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 94.0, flat=False, net=0.090)
        self.assertEqual(orders.close_all, [{"reduce_only": True}])
        self.assertTrue(strategy._risk_exiting)
        self.assertEqual(strategy._entry_price, 100.0)

        # Exit denied, position still held: close again on the next bar.
        _run_bar(strategy, orders, 94.0, flat=False, net=0.090)
        self.assertEqual(orders.close_all, [{"reduce_only": True}] * 2)
        self.assertTrue(strategy._risk_exiting)
        self.assertEqual(orders.submitted, [])

        # Pending close: wait without resubmitting.
        strategy._has_pending = lambda: True
        _run_bar(strategy, orders, 94.0, flat=False, net=0.090)
        self.assertEqual(len(orders.close_all), 2)

        # Flat with nothing pending: the latch and grid state clear.
        strategy._has_pending = lambda: False
        _run_bar(strategy, orders, 94.0, flat=True)
        self.assertFalse(strategy._risk_exiting)
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertFalse(any(strategy._order_open))
        self.assertEqual(len(orders.close_all), 2)
        self.assertEqual(orders.submitted, [])

    def test_exit_pending_state_survives_platform_snapshot_encoding(self) -> None:
        strategy = self._held()
        orders = _Orders(strategy)
        _run_bar(strategy, orders, 106.0, flat=False, net=0.090)
        restored = json.loads(json.dumps(strategy._pending_legs))
        self.assertEqual(restored, strategy._pending_legs)
        self.assertEqual(json.loads(json.dumps(strategy._risk_exiting)), False)


class ResumeReconcileTests(unittest.TestCase):
    """EP-363: restored legs are dropped when the account is flat with no live orders."""

    def _start(self, strategy: AdaptiveBoundsGridLong, orders: _Orders, *, flat: bool) -> None:
        portfolio = SimpleNamespace(is_flat=lambda _instrument_id: flat)
        with (
            patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio),
            patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=orders.cache),
        ):
            strategy._reconcile_restored_legs()

    def _restored(self) -> AdaptiveBoundsGridLong:
        strategy = _grid_strategy()
        strategy._order_open = [True] * 5 + [False]
        strategy._entry_price = 71.95
        strategy._hold_bars = 4
        strategy._risk_exiting = True
        strategy._pending_legs = {"O-old": {"legs": [[5, 0.01]], "filled": 0.0, "price": 71.95}}
        return strategy

    def test_flat_without_live_orders_clears_restored_legs(self) -> None:
        strategy = self._restored()
        self._start(strategy, _Orders(strategy), flat=True)
        self.assertFalse(any(strategy._order_open))
        self.assertEqual(strategy._pending_legs, {})
        self.assertEqual((strategy._entry_price, strategy._hold_bars), (0.0, 0))
        self.assertFalse(strategy._risk_exiting)

    def test_held_position_keeps_restored_legs(self) -> None:
        strategy = self._restored()
        self._start(strategy, _Orders(strategy), flat=False)
        self.assertEqual(sum(strategy._order_open), 5)
        self.assertEqual(strategy._entry_price, 71.95)
        self.assertEqual(strategy._pending_legs, {})

    def test_live_entry_order_keeps_restored_state(self) -> None:
        strategy = self._restored()
        self._start(strategy, _Orders(strategy, open_ids=("O-old",)), flat=True)
        self.assertEqual(sum(strategy._order_open), 5)
        self.assertIn("O-old", strategy._pending_legs)

    def test_restored_state_survives_platform_snapshot_encoding(self) -> None:
        # The platform's auto resume keeps only JSON-simple attributes.
        strategy = self._restored()
        _fill(strategy, _Orders(strategy), "O-old", "0.010", closed=False)
        restored = json.loads(json.dumps(strategy._pending_legs))
        self.assertEqual(restored, strategy._pending_legs)


if __name__ == "__main__":
    unittest.main()
