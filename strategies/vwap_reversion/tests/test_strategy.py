from __future__ import annotations

import unittest
from datetime import date
from datetime import datetime
from datetime import timezone
from unittest.mock import MagicMock

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus
from nautilus_trader.common.component import TestClock
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import PositionId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.position import Position
from nautilus_trader.portfolio.portfolio import Portfolio
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.test_kit.stubs.events import TestEventStubs
from nautilus_trader.test_kit.stubs.execution import TestExecStubs
from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs

from strategies.vwap_reversion.strategy import VwapReversion
from strategies.vwap_reversion.strategy import VwapReversionConfig
from strategies.vwap_reversion.strategy import decide_bar_action
from strategies.vwap_reversion.strategy import deviation_pct
from strategies.vwap_reversion.strategy import entry_signal
from strategies.vwap_reversion.strategy import roll_session_bars
from strategies.vwap_reversion.strategy import should_exit_long
from strategies.vwap_reversion.strategy import should_exit_short


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
TEST_INSTRUMENT = TestInstrumentProvider.ethusdt_perp_binance()


def make_config(**overrides) -> VwapReversionConfig:
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return VwapReversionConfig(**values)


def _wired_strategy(config: VwapReversionConfig | None = None):
    """Register a strategy against real Cache/Portfolio/MessageBus/Clock components."""
    clock = TestClock()
    msgbus = MessageBus(trader_id=TestIdStubs.trader_id(), clock=clock)
    cache = Cache(database=None)
    cache.add_instrument(TEST_INSTRUMENT)
    portfolio = Portfolio(msgbus=msgbus, cache=cache, clock=clock)
    strategy = VwapReversion(config or make_config())
    strategy.register(
        trader_id=TestIdStubs.trader_id(),
        portfolio=portfolio,
        msgbus=msgbus,
        cache=cache,
        clock=clock,
    )
    strategy.instrument = TEST_INSTRUMENT  # bypass on_start (no DataEngine in unit tests)
    return strategy, cache, portfolio


def _make_bar(close: float, *, hour: int, volume: float = 10.0, day: int = 1) -> Bar:
    ts = int(datetime(2026, 8, day, hour, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


def _add_open_order(cache: Cache, strategy: VwapReversion, client_order_id: str) -> None:
    order = TestExecStubs.make_accepted_order(
        instrument=TEST_INSTRUMENT,
        order_side=OrderSide.BUY,
        quantity=TEST_INSTRUMENT.make_qty(1),
        price=TEST_INSTRUMENT.make_price(2000),
        strategy_id=strategy.id,
        client_order_id=ClientOrderId(client_order_id),
    )
    cache.add_order(order)
    cache.update_order(order)  # indexes ACCEPTED orders into orders_open


def _seed_long_position(cache: Cache, portfolio: Portfolio, strategy: VwapReversion) -> None:
    order = TestExecStubs.limit_order(
        instrument=TEST_INSTRUMENT,
        order_side=OrderSide.BUY,
        quantity=TEST_INSTRUMENT.make_qty(1),
        price=TEST_INSTRUMENT.make_price(2000),
        strategy_id=strategy.id,
        client_order_id=ClientOrderId("O-LONG-1"),
    )
    order.apply(TestEventStubs.order_submitted(order=order))
    order.apply(TestEventStubs.order_accepted(order=order))
    fill = TestEventStubs.order_filled(
        order=order,
        instrument=TEST_INSTRUMENT,
        strategy_id=strategy.id,
        position_id=PositionId("P-LONG-1"),
        last_px=TEST_INSTRUMENT.make_price(2000),
    )
    order.apply(fill)
    position = Position(instrument=TEST_INSTRUMENT, fill=fill)
    cache.add_position(position, OmsType.NETTING)
    portfolio.update_position(TestEventStubs.position_opened(position))


class VwapReversionTests(unittest.TestCase):
    def test_default_config_constructs_strategy(self) -> None:
        strategy = VwapReversion(make_config())
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(strategy.config.entry_deviation_pct, 1.5)
        self.assertEqual(strategy.config.min_bars_in_session, 4)
        self.assertTrue(strategy.config.allow_short)

    def test_invalid_threshold_order_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            VwapReversion(make_config(take_profit_deviation_pct=2.0, entry_deviation_pct=1.5))
        with self.assertRaises(ValueError):
            VwapReversion(make_config(entry_deviation_pct=5.0, stop_deviation_pct=4.0))

    def test_deviation_pct_handles_positive_and_negative(self) -> None:
        self.assertAlmostEqual(deviation_pct(101.5, 100.0), 1.5)
        self.assertAlmostEqual(deviation_pct(98.0, 100.0), -2.0)
        with self.assertRaises(ValueError):
            deviation_pct(100.0, 0.0)

    def test_session_bars_roll_across_utc_days(self) -> None:
        day, count = roll_session_bars(
            current_session_date=None,
            bars_in_session=0,
            bar_date=date(2026, 8, 1),
        )
        self.assertEqual(day, date(2026, 8, 1))
        self.assertEqual(count, 1)

        day, count = roll_session_bars(
            current_session_date=day,
            bars_in_session=count,
            bar_date=date(2026, 8, 1),
        )
        self.assertEqual(count, 2)

        day, count = roll_session_bars(
            current_session_date=day,
            bars_in_session=count,
            bar_date=date(2026, 8, 2),
        )
        self.assertEqual(day, date(2026, 8, 2))
        self.assertEqual(count, 1)

    def test_entry_signal_respects_session_ready_and_allow_short(self) -> None:
        self.assertIsNone(
            entry_signal(
                deviation=-2.0,
                entry_deviation_pct=1.5,
                allow_short=True,
                session_ready=False,
            ),
        )
        self.assertEqual(
            entry_signal(
                deviation=-2.0,
                entry_deviation_pct=1.5,
                allow_short=True,
                session_ready=True,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            entry_signal(
                deviation=2.0,
                entry_deviation_pct=1.5,
                allow_short=True,
                session_ready=True,
            ),
            OrderSide.SELL,
        )
        self.assertIsNone(
            entry_signal(
                deviation=2.0,
                entry_deviation_pct=1.5,
                allow_short=False,
                session_ready=True,
            ),
        )
        self.assertIsNone(
            entry_signal(
                deviation=0.5,
                entry_deviation_pct=1.5,
                allow_short=True,
                session_ready=True,
            ),
        )

    def test_exit_helpers_cover_take_profit_and_stop(self) -> None:
        self.assertTrue(
            should_exit_long(
                deviation=-0.1,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )
        self.assertTrue(
            should_exit_long(
                deviation=-4.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )
        self.assertFalse(
            should_exit_long(
                deviation=-1.0,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )
        self.assertTrue(
            should_exit_short(
                deviation=0.1,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )
        self.assertTrue(
            should_exit_short(
                deviation=4.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )
        self.assertFalse(
            should_exit_short(
                deviation=1.0,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
            ),
        )

    def test_exit_is_available_when_session_not_ready(self) -> None:
        """Exits must not depend on min_bars_in_session maturity."""
        self.assertEqual(
            decide_bar_action(
                deviation=-0.1,
                is_long=True,
                is_short=False,
                entry_deviation_pct=1.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
                allow_short=True,
                session_ready=False,
            ),
            "exit",
        )
        self.assertEqual(
            decide_bar_action(
                deviation=4.5,
                is_long=False,
                is_short=True,
                entry_deviation_pct=1.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
                allow_short=True,
                session_ready=False,
            ),
            "exit",
        )

    def test_session_threshold_blocks_entry_but_not_exit_path(self) -> None:
        self.assertIsNone(
            decide_bar_action(
                deviation=-2.0,
                is_long=False,
                is_short=False,
                entry_deviation_pct=1.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
                allow_short=True,
                session_ready=False,
            ),
        )
        self.assertEqual(
            decide_bar_action(
                deviation=-2.0,
                is_long=False,
                is_short=False,
                entry_deviation_pct=1.5,
                take_profit_deviation_pct=0.2,
                stop_deviation_pct=4.0,
                allow_short=True,
                session_ready=True,
            ),
            "enter_long",
        )

    def test_on_bar_open_order_guard_blocks_entry(self) -> None:
        strategy, cache, _portfolio = _wired_strategy()
        enter = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]
        _add_open_order(cache, strategy, "O-GUARD-1")
        self.assertTrue(
            cache.orders_open(instrument_id=INSTRUMENT, strategy_id=strategy.id),
        )

        for hour in range(4):
            strategy.on_bar(_make_bar(100.0, hour=hour))
        strategy.on_bar(_make_bar(98.0, hour=4))

        enter.assert_not_called()

    def test_on_bar_flat_session_ready_enters_long(self) -> None:
        strategy, _cache, _portfolio = _wired_strategy()
        enter = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]

        for hour in range(4):
            strategy.on_bar(_make_bar(100.0, hour=hour))
        self.assertEqual(strategy._bars_in_session, 4)
        enter.assert_not_called()

        strategy.on_bar(_make_bar(98.0, hour=4))
        enter.assert_called_once_with(OrderSide.BUY, 98.0)

    def test_on_bar_exit_ignores_session_ready_when_long(self) -> None:
        """Real on_bar path must flatten even before min_bars_in_session."""
        strategy, cache, portfolio = _wired_strategy()
        enter = MagicMock()
        close_all = MagicMock()
        strategy._enter = enter  # type: ignore[method-assign]
        strategy.close_all_positions = close_all  # type: ignore[method-assign]
        _seed_long_position(cache, portfolio, strategy)
        self.assertTrue(portfolio.is_net_long(INSTRUMENT))

        # One bar: VWAP equals close (deviation 0) => take-profit exit, but
        # bars_in_session=1 < min_bars_in_session=4 so session_ready is False.
        # V3: close at the seeded entry (2000) so the added percent stop stays inactive.
        strategy.on_bar(_make_bar(2000.0, hour=0))
        self.assertEqual(strategy._bars_in_session, 1)
        close_all.assert_called_once_with(INSTRUMENT, reduce_only=True)
        enter.assert_not_called()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_reversion import strategy as _module
from strategies.vwap_reversion.strategy import VwapReversion as _Strategy
from strategies.vwap_reversion.strategy import VwapReversionConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._position_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "vwap-reversion"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: notional_fraction 0.3 -> leverage 1 x order_fraction 0.3.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- V3 behaviour harness: real strategy logic, stubbed engine surfaces ------------

from nautilus_trader.model.data import Bar as _Bar
from nautilus_trader.model.objects import Price as _Price
from nautilus_trader.model.objects import Quantity as _Quantity

_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


class _Harness(_Strategy):
    portfolio = property(lambda self: self._t_pf)
    cache = property(lambda self: self._t_cache)
    order_factory = property(lambda self: self._t_factory)

    def cancel_all_orders(self, instrument_id, *args, **kwargs):
        self._t_calls.append(("cancel",))

    def close_all_positions(self, instrument_id, *args, reduce_only=True, **kwargs):
        self._t_calls.append(("close", reduce_only))

    def submit_order(self, order, *args, **kwargs):
        self._t_calls.append((order.kind, order.side))

    def unsubscribe_bars(self, *args, **kwargs):
        pass


def _harness(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **overrides):
    h = _Harness(_v3_config(**overrides))
    live = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    h._t_calls = []
    h._t_pf = _NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"])
    h._t_cache = _NS(positions_open=lambda **kw: live["positions"],
                     orders_open=lambda **kw: [1] if live["pending"] else [],
                     orders_inflight=lambda **kw: [])
    h._t_factory = _NS(
        market=lambda **kw: _NS(kind="market", side=kw["order_side"]),
        stop_market=lambda **kw: _NS(kind="stop_market", side=kw["order_side"]),
    )
    h.instrument = _NS(make_price=lambda p: p, price_increment=_NS(as_double=lambda: 0.01), multiplier=1)
    setattr(h, "_position_quantity", lambda price: 1.0)
    if signal is not None:
        setattr(h, "vwap", _NS(handle_bar=lambda bar: None, initialized=True, value=signal))
    h._update_session = lambda bar: setattr(h, "_bars_in_session", 10)
    return h, h._t_calls, live


def _hbar(close=100.0, *, high=None, low=None, open_=None, ts=0):
    open_ = close if open_ is None else open_
    high = max(open_, close) + 1.0 if high is None else high
    low = min(open_, close) - 1.0 if low is None else low
    return _Bar(bar_type=_v3_config().bar_type, open=_Price.from_str(f"{open_:.4f}"),
                high=_Price.from_str(f"{high:.4f}"), low=_Price.from_str(f"{low:.4f}"),
                close=_Price.from_str(f"{close:.4f}"), volume=_Quantity.from_str("1"),
                ts_event=ts, ts_init=ts)


def _hflat(live):
    live.update(long=False, short=False, positions=[])


def _hopens(calls):
    return [c for c in calls if c[0] in ("market", "stop_market")]


def test_long_loss_exit_latches_reduce_only_until_flat():
    h, calls, live = _harness(long=True)
    assert h._guard(_hbar(100.0, low=100.0 * (1 - _PCT / 100) + 0.01)) is False and calls == []
    assert h._guard(_hbar(100.0, low=100.0 * (1 - _PCT / 100))) is True
    assert calls == [("cancel",), ("close", True)] and h._exit_pending
    _hflat(live)
    live["pending"] = True
    assert h._guard(_hbar()) is True and not _hopens(calls)
    live["pending"] = False
    assert h._guard(_hbar()) is False and not h._exit_pending and not _hopens(calls)


def test_restart_rebuilds_loss_exit_from_avg_px_open():
    h, calls, live = _harness(long=True, avg=200.0)
    a = 200.0
    assert h._guard(_hbar(a, low=a * (1 - _PCT / 100) + 0.01)) is False and calls == []
    assert h._guard(_hbar(a, low=a * (1 - _PCT / 100))) is True
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    h, calls, live = _harness(long=True, record=False)
    assert h._guard(_hbar()) is True
    assert calls == [("cancel",), ("close", True)] and h._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    h, calls, live = _harness(long=True)
    h._deferred_entry = (_Side.BUY, 100.0)
    h.on_stop()
    assert calls[:2] == [("cancel",), ("close", True)] and h._deferred_entry is None


def test_pending_order_blocks_entry():
    h, calls, live = _harness(pending=True, signal=102.0)
    h.on_bar(_hbar())
    assert not _hopens(calls)


def test_flat_entry_signal_opens_through_sizing_path():
    h, calls, live = _harness(signal=102.0)
    h.on_bar(_hbar())
    assert _hopens(calls) == [("market", _Side.BUY)]


def test_short_loss_exit_at_boundary():
    h, calls, live = _harness(short=True)
    assert h._guard(_hbar(100.0, high=100.0 * (1 + _PCT / 100) - 0.01)) is False and calls == []
    assert h._guard(_hbar(100.0, high=100.0 * (1 + _PCT / 100))) is True
    assert calls == [("cancel",), ("close", True)]


def test_stop_bar_ignores_reversion_signal():
    h, calls, live = _harness(long=True, signal=102.0)
    h.on_bar(_hbar(100.0, low=100.0 * (1 - _PCT / 100)))
    assert calls == [("cancel",), ("close", True)] and not _hopens(calls)


def test_demo_preset_constructs():
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = dict(_v3_preset("demo_1m")["strategy"])
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    assert set(cfg) == set(_v3_preset()["strategy"])
    _Strategy(_Config(**cfg))


if __name__ == "__main__":
    unittest.main()
