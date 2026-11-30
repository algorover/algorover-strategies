"""Behaviour checks for Starling Day-Open Grid Maker Scalper: managed sizing, exits, faults and declared limits. No live orders."""
import ast
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import LiquiditySide, OrderSide, TriggerType
from nautilus_trader.model.identifiers import InstrumentId, StrategyId
from nautilus_trader.model.objects import Price, Quantity

from strategies.starling_grid_maker_scalper import strategy as module
from strategies.starling_grid_maker_scalper.strategy import StarlingGridMakerScalper as Strategy
from strategies.starling_grid_maker_scalper.strategy import StarlingGridMakerScalperConfig as Config


PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs/default.json").read_text())
EQUITY = 100000.0


def make_config(**overrides):
    values = {**PRESET["strategy"], **overrides}
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return Config(**values)


def instrument(contract=1.0, min_notional=5.0):
    return NS(multiplier=contract, min_quantity=Quantity.from_str("0.001"), min_notional=min_notional, max_quantity=None,
              price_increment=Price.from_str("0.0001"), price_precision=4,
              make_qty=lambda q, round_down=True: Quantity.from_str(f"{math.floor(float(q) * 1000) / 1000:.3f}"),
              make_price=lambda p: Price.from_str(f"{float(p):.4f}"))


class Orders:
    """Order factory double that records keyword arguments and hands out client order ids."""

    def __init__(self):
        self.made = []

    def _make(self, kind, **kwargs):
        order = NS(client_order_id=f"{kind}-{len(self.made)}", kind=kind, **kwargs)
        self.made.append(order)
        return order

    def limit(self, **kwargs):
        return self._make("limit", **kwargs)

    def stop_market(self, **kwargs):
        return self._make("stop_market", **kwargs)

    def market(self, **kwargs):
        return self._make("market", **kwargs)


def stub(position=None, **overrides):
    config = make_config(**overrides)
    s = NS(config=config, instrument=instrument(), portfolio=object(), id=StrategyId("S-001"),
           clock=NS(timestamp_ns=lambda: 1), log=Mock(), order_factory=Orders(), submit_order=Mock(),
           cancel_order=Mock(), modify_order=Mock(), cancel_all_orders=Mock())
    positions = [position] if position is not None else []
    s.cache = NS(positions_open=lambda **kw: positions, order=lambda oid: None, orders_open=lambda **kw: [], orders_inflight=lambda **kw: [])
    for name in dir(Strategy):
        value = Strategy.__dict__.get(name)
        if callable(value) and not isinstance(value, type) and name not in ("__init__",) and not name.startswith("__"):
            setattr(s, name, MethodType(value, s))
    for name, value in vars(Strategy).items():
        if name.isupper():
            setattr(s, name, value)  # behaviour flags and signal constants
    s._max_exposure_units = Strategy._max_exposure_units
    s._init_signal(config)
    s._reset_core()
    s._startup_checked = True
    return s


def long_position(qty="1.500", price=100.0):
    return NS(signed_qty=float(qty), quantity=Quantity.from_str(qty), avg_px_open=price, instrument_id=PRESET["strategy"]["instrument_id"])


def events(capsys):
    return [json.loads(line[11:]) for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]


def snapshot(gross=0.0, reserved=0.0, equity=EQUITY):
    return NS(current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)


# ------------------------------------------------------------------ declared limits


def test_default_preset_constructs_and_respects_declared_limits():
    config = make_config()
    strategy = Strategy(config)
    units = Strategy._max_exposure_units(config)
    assert units * config.order_fraction <= config.max_total_exposure_fraction
    assert units * config.leverage * config.order_fraction <= config.max_equivalent_leverage
    assert strategy.config.stop_loss_pct > 0 and strategy.config.max_hold_bars > 0
    venue = PRESET["backtest"]["venues"]["BINANCE"]
    assert (venue["maker_fee_bps"], venue["taker_fee_bps"], venue["default_leverage"]) == (0.0, 2.0, 1)


@pytest.mark.parametrize("overrides", [
    {"stop_loss_pct": 0.0}, {"stop_loss_pct": 0.3}, {"stop_loss_pct": 60.0}, {"max_hold_bars": 0}, {"order_fraction": 1.2}, {"leverage": 0.5},
    {"max_total_exposure_fraction": 0.5}, {"max_equivalent_leverage": 0.5},
])
def test_invalid_risk_parameters_are_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(make_config(**overrides))


# ------------------------------------------------------------------ managed sizing


@pytest.mark.parametrize("gross,reserved", [(0.0, 0.0), (95000.0, 0.0), (0.0, 95000.0), (300000.0, 0.0), (0.0, 300000.0), (200000.0, 100000.0)])
def test_openings_use_runtime_exposure_and_emit_exact_outcome(gross, reserved, capsys):
    s = stub()
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot(gross, reserved)):
        quantity = s._opening_quantity(100.0, 1.0)
    target = EQUITY * s.config.leverage * s.config.order_fraction
    allowed = gross + reserved + target <= EQUITY * s.config.max_equivalent_leverage
    event = events(capsys)[-1]
    assert (quantity is not None) == allowed
    if allowed:
        assert event["event"] == "order_sizing.approved"
        assert float(quantity) == pytest.approx(target / 100.0, abs=0.001)
        assert event["context"]["current_gross_exposure"] == gross
        assert event["context"]["reserved_open_order_exposure"] == reserved
    else:
        assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
        assert event["error"]["effect"] == "known_no_effect"
        assert event["error"]["retry_safe"] is False


def test_size_multiplier_and_contract_multiplier_scale_quantity(capsys):
    s = stub()
    s.instrument = instrument(contract=2.0)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
        full = s._opening_quantity(100.0, 1.0)
        half = s._opening_quantity(100.0, 0.5)
    assert float(full) == pytest.approx(EQUITY * s.config.order_fraction / 200.0, abs=0.001)
    assert float(half) == pytest.approx(float(full) / 2.0, abs=0.001)


def test_minimum_notional_rejection_uses_shared_code(capsys):
    s = stub()
    s.instrument = instrument(min_notional=10_000_000.0)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
        assert s._opening_quantity(100.0, 1.0) is None
    assert events(capsys)[-1]["error"]["code"] == "order_size_below_minimum"


def test_every_capital_fraction_decision_passes_explicit_exposure():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "capital_fraction_decision"]
    assert calls
    for call in calls:
        names = {keyword.arg for keyword in call.keywords}
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"} <= names


def test_post_entry_is_post_only_and_tracked(capsys):
    s = stub()
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
        s._post_entry(1, Price.from_str("99.0000"), 1.0, "bid")
    order = s.order_factory.made[-1]
    assert order.kind == "limit" and order.post_only is True and order.order_side == OrderSide.BUY
    assert s._entries[order.client_order_id] == (1, "bid")


# ------------------------------------------------------------------ exits


def test_exits_are_reduce_only_on_the_actual_position():
    s = stub(position=long_position())
    s._place_exits()
    stops = [o for o in s.order_factory.made if o is not None and o.kind == "stop_market"]
    assert len(stops) == 1
    stop = stops[0]
    assert stop.reduce_only is True and stop.order_side == OrderSide.SELL and stop.trigger_type == TriggerType.LAST_PRICE
    assert float(stop.trigger_price) == pytest.approx(100.0 * (1 - s.config.stop_loss_pct / 100.0), abs=1e-4)
    assert stop.quantity == Quantity.from_str("1.500")
    for order in s.order_factory.made:
        if order is not None and order.kind == "limit":
            assert order.reduce_only is True and order.quantity == Quantity.from_str("1.500")


def test_time_limit_closes_reduce_only_at_market():
    s = stub(position=long_position())
    s._ready = lambda: True
    s._position_bars = s.config.max_hold_bars - 1
    bar = NS(bar_type=s.config.bar_type, ts_event=1, close=NS(as_double=lambda: 100.0), open=NS(as_double=lambda: 100.0),
             high=NS(as_double=lambda: 100.5), low=NS(as_double=lambda: 99.5), volume=NS(as_double=lambda: 10.0))
    s.on_bar(bar)
    market = [o for o in s.order_factory.made if o is not None and o.kind == "market"]
    assert market and market[-1].reduce_only is True and market[-1].order_side == OrderSide.SELL
    assert market[-1].quantity == Quantity.from_str("1.500")


def test_rejected_exit_falls_back_to_reduce_only_close():
    s = stub(position=long_position())
    s._place_exits()
    stop = next(o for o in s.order_factory.made if o is not None and o.kind == "stop_market")
    s.on_order_rejected(NS(client_order_id=stop.client_order_id, reason="test", due_post_only=False))
    market = [o for o in s.order_factory.made if o is not None and o.kind == "market"]
    assert market and market[-1].reduce_only is True




def test_paired_entries_share_one_sizing_price_so_a_second_fill_closes(capsys):
    s = stub()
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
        bid = s._opening_quantity(99.0, 1.0, sizing_price=100.0)
        ask = s._opening_quantity(101.0, 1.0, sizing_price=100.0)
    assert bid == ask


def test_position_close_does_not_quote_mid_bar():
    s = stub(position=long_position())
    s._quote = Mock()
    s.on_position_closed(NS(instrument_id=s.config.instrument_id))
    s._quote.assert_not_called()




def test_paired_entries_keep_equal_post_only_quantity(capsys):
    s, first = opening_pair()
    second = accept_first_leg(s, first)
    assert first.order_side == OrderSide.BUY and second.order_side == OrderSide.SELL
    assert first.quantity == second.quantity and first.post_only and second.post_only
    sizing = events(capsys)[-1]["context"]
    assert sizing["reserved_open_order_exposure"] == pytest.approx(float(first.quantity) * 99.0)


def opening_pair(instrument_id="UNIUSDT-PERP.BINANCE"):
    from nautilus_trader.common.component import TestClock

    s = stub(instrument_id=instrument_id, bar_type=f"{instrument_id}-1-MINUTE-LAST-EXTERNAL")
    s._last_close = 100.0
    s._entry_levels = lambda: [(1, 99.0, 1.0, "bid"), (-1, 101.0, 1.0, "ask")]
    s.clock = TestClock()
    orders = {}
    s.cache.order = orders.get

    def submit(order):
        order.is_open = False
        order.is_closed = False
        order.is_pending_cancel = False
        order.filled_qty = Quantity.from_str("0")
        orders[order.client_order_id] = order

    s.submit_order.side_effect = submit
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
        s._quote()
    return s, s.submit_order.call_args.args[0]


def advance_clock(s, to_ns):
    for handler in s.clock.advance_time(to_ns):
        handler.handle()


def accept_first_leg(s, first):
    first.is_open = True
    s.on_order_accepted(NS(client_order_id=first.client_order_id))
    s.submit_order.assert_called_once()
    advance_clock(s, s.clock.timestamp_ns() + 1)
    assert s.submit_order.call_count == 2
    return s.submit_order.call_args.args[0]


@pytest.mark.parametrize("instrument_id", [
    "UNIUSDT-PERP.BINANCE", "BTC_USDT-PERP.GATEIO", "BTC-USDT-SWAP.OKX",
])
def test_opening_pair_retries_only_the_locally_denied_second_leg(instrument_id):
    s, first = opening_pair(instrument_id)
    advance_clock(s, 5_000_000_000)
    s.submit_order.assert_called_once()
    denied = accept_first_leg(s, first)
    advance_clock(s, 10_000_000_000)
    assert s.submit_order.call_count == 2  # the previous attempt's outcome is still unknown
    s.on_order_denied(NS(client_order_id=denied.client_order_id, reason="order_unconfirmed"))
    s._quote()
    assert not s._faulted and s.submit_order.call_count == 2
    advance_clock(s, 15_000_000_000)
    second = s.submit_order.call_args.args[0]
    assert second.client_order_id != denied.client_order_id
    assert second.quantity == first.quantity
    assert second.order_side == OrderSide.SELL and second.post_only
    second.is_open = True
    s.on_order_accepted(NS(client_order_id=second.client_order_id))
    assert not s.clock.timer_names
    assert set(s._entries) == {first.client_order_id, second.client_order_id}
    first.is_open = False
    first.is_closed = True
    s.on_order_filled(NS(instrument_id=s.config.instrument_id, client_order_id=first.client_order_id,
                         liquidity_side=LiquiditySide.MAKER, last_qty=first.quantity, last_px=first.price))
    s.cancel_order.assert_called_once_with(second)


def test_first_partial_fill_prevents_retry_and_cancels_remaining_quantity():
    s, first = opening_pair()
    denied = accept_first_leg(s, first)
    s.on_order_denied(NS(client_order_id=denied.client_order_id, reason="order_unconfirmed"))
    first.filled_qty = Quantity.from_str("0.500")
    advance_clock(s, 5_000_000_000)
    assert s.submit_order.call_count == 2 and not s.clock.timer_names and not s._faulted
    s.cancel_order.assert_called_once_with(first)


def test_opening_pair_times_out_without_resending_an_unacknowledged_order():
    s, first = opening_pair()
    second = accept_first_leg(s, first)
    advance_clock(s, module.ENTRY_PAIR_TIMEOUT_NS)
    assert s.submit_order.call_count == 2 and s._faulted and not s.clock.timer_names
    s.cancel_order.assert_called_once_with(first)
    second.is_open = True
    s.on_order_accepted(NS(client_order_id=second.client_order_id))
    assert s.cancel_order.call_args.args == (second,)


def test_opening_pair_keeps_other_runtime_denials_as_faults():
    s, first = opening_pair()
    second = accept_first_leg(s, first)
    s.on_order_denied(NS(client_order_id=second.client_order_id, reason="exposure_limit_exceeded"))
    assert s._faulted and not s.clock.timer_names
    s.cancel_order.assert_called_once_with(first)


def test_opening_pair_cleans_up_after_second_leg_post_only_rejection():
    s, first = opening_pair()
    second = accept_first_leg(s, first)
    s.on_order_rejected(NS(client_order_id=second.client_order_id, due_post_only=True, reason="would take liquidity"))
    assert not s._faulted and not s.clock.timer_names
    s.cancel_order.assert_called_once_with(first)


def test_opening_pair_timers_stop_with_strategy_before_second_leg_is_sent():
    s, first = opening_pair()
    s.close_all_positions = Mock()
    s.unsubscribe_bars = Mock()
    first.is_open = True
    s.on_order_accepted(NS(client_order_id=first.client_order_id))
    s.on_stop()
    s.cancel_all_orders.assert_called_once_with(s.config.instrument_id)
    assert s.clock.advance_time(10_000_000_000) == []
    assert not s.clock.timer_names and s._pending_entry_pair is None
    s.submit_order.assert_called_once()


def test_exits_wait_for_a_partially_filled_opening_order():
    s = stub(position=long_position())
    partial = NS(is_closed=False, filled_qty=Quantity.from_str("0.500"), is_open=True, is_pending_cancel=False)
    s._entries["limit-p"] = (1, "bid")
    s.cache.order = lambda oid: partial
    s.on_position_opened(NS(instrument_id=s.config.instrument_id))
    assert not [o for o in s.order_factory.made if o is not None and o.kind == "stop_market"]
    partial.is_closed = True
    s.on_order_canceled(NS(client_order_id="limit-p"))
    stops = [o for o in s.order_factory.made if o is not None and o.kind == "stop_market"]
    assert len(stops) == 1 and stops[0].quantity == Quantity.from_str("1.500")


def test_completed_bar_restores_missing_exits():
    s = stub(position=long_position())
    s._ready = lambda: True
    bar = NS(bar_type=s.config.bar_type, ts_event=1, close=NS(as_double=lambda: 100.0), open=NS(as_double=lambda: 100.0),
             high=NS(as_double=lambda: 100.5), low=NS(as_double=lambda: 99.5), volume=NS(as_double=lambda: 10.0))
    s.on_bar(bar)
    assert [o for o in s.order_factory.made if o is not None and o.kind == "stop_market"]




def test_exits_are_placed_once_per_position_size_and_in_flight_exits_are_cancelled():
    s = stub(position=long_position())
    s._exits_deferred = True
    s._settle_exits()
    s._exits_deferred = True
    s._settle_exits()
    assert len([o for o in s.order_factory.made if o is not None and o.kind == "stop_market"]) == 1
    inflight = NS(is_closed=False, is_pending_cancel=False, is_open=False)
    s.cache.order = lambda oid: inflight
    s._cancel_exits()
    assert s.cancel_order.call_count == len(s._exits)


# ------------------------------------------------------------------ exceptions


def test_rejected_opening_latches_and_closes_reduce_only():
    s = stub(position=long_position())
    s._entries["limit-x"] = (1, "bid")
    s.on_order_rejected(NS(client_order_id="limit-x", reason="insufficient margin", due_post_only=False))
    assert s._faulted is True
    market = [o for o in s.order_factory.made if o is not None and o.kind == "market"]
    assert market and market[-1].reduce_only is True
    before = len(s.order_factory.made)
    s._quote()
    assert len(s.order_factory.made) == before


def test_post_only_rejection_is_an_expected_maker_outcome():
    s = stub()
    s._entries["limit-x"] = (1, "bid")
    s.on_order_rejected(NS(client_order_id="limit-x", reason="would take liquidity", due_post_only=True))
    assert s._faulted is False and "limit-x" not in s._entries


def test_denied_opening_latches():
    s = stub()
    s._entries["limit-x"] = (1, "bid")
    s.on_order_denied(NS(client_order_id="limit-x", reason="exception_protection: exposure_limit_exceeded"))
    assert s._faulted is True


def test_restart_with_untracked_position_closes_reduce_only():
    s = stub(position=long_position())
    assert s._restart_guard() is True
    s.cancel_all_orders.assert_called_once()
    market = [o for o in s.order_factory.made if o is not None and o.kind == "market"]
    assert market and market[-1].reduce_only is True


def test_restart_guard_ignores_a_flat_account():
    s = stub()
    assert s._restart_guard() is False


# ------------------------------------------------------------------ signal


def feed(s, ts, open_, close):
    s._on_bar_signal(NS(ts_event=ts, close=NS(as_double=lambda: close), open=NS(as_double=lambda: open_), high=NS(as_double=lambda: max(open_, close) + 0.1),
                        low=NS(as_double=lambda: min(open_, close) - 0.1), volume=NS(as_double=lambda: 10.0)))
    s._last_close = close


def test_grid_lines_come_from_the_day_open_and_bracket_the_close():
    s = stub()
    day, bar = s.DAY_NS, 180_000_000_000
    feed(s, day + bar, 100.0, 100.2)
    feed(s, day + 2 * bar, 100.2, 100.37)
    assert s._ready() and s._anchor == 100.0
    (d1, bid, m1, k1), (d2, ask, m2, k2) = s._entry_levels()
    step = 100.0 * s.config.grid_step_pct / 100.0
    gap = 100.37 * s.config.min_level_distance_pct / 100.0
    assert (d1, k1, d2, k2) == (1, "bid", -1, "ask") and m1 == m2 == 1.0
    assert 100.37 - gap - step - 1e-9 < bid <= 100.37 - gap + 1e-9
    assert 100.37 + gap - 1e-9 <= ask < 100.37 + gap + step + 1e-9
    for level in (bid, ask):
        assert abs((level - 100.0) / step - round((level - 100.0) / step)) < 1e-6
    feed(s, 2 * day, 100.5, 100.6)        # closes exactly at midnight: still the old day
    assert s._anchor == 100.0
    feed(s, 2 * day + bar, 120.0, 120.1)  # first bar of the next UTC day re-anchors the grid
    assert s._anchor == 120.0

