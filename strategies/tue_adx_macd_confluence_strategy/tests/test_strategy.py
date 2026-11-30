from __future__ import annotations

import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.tue_adx_macd_confluence_strategy import TueAdxMacdConfluenceStrategy
from strategies.tue_adx_macd_confluence_strategy import TueAdxMacdConfluenceStrategyConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TueAdxMacdConfluenceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = TueAdxMacdConfluenceStrategy(self.config)

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        self.assertTrue(self.config.restrict_trading_times)
        self.assertEqual(self.config.trading_session, "0930-1600:23456")
        self.assertEqual(self.config.stop_loss_value, 1.0)
        self.assertEqual(self.config.adx_length, 14)
        self.assertEqual(self.config.adx_smoothing, 10)
        self.assertEqual(self.config.macd_fast_period, 12)
        self.assertEqual(self.config.macd_slow_period, 26)
        self.assertEqual(self.config.macd_signal_period, 9)

    def test_transition_preserves_direction_exits_and_no_same_side_reentry(self) -> None:
        self.assertEqual(
            self.strategy._transition(25.0, 10.0, 2.0, 1.0),
            (True, False, False, False),
        )
        self.assertEqual(
            self.strategy._transition(15.0, 15.0, 1.0, 1.0),
            (False, False, True, False),
        )
        self.assertEqual(
            self.strategy._transition(25.0, 10.0, 2.0, 1.0),
            (False, False, False, False),
        )
        self.assertEqual(
            self.strategy._transition(10.0, 25.0, -2.0, -1.0),
            (False, True, True, False),
        )

    def test_session_parser_uses_pine_day_numbers(self) -> None:
        start, end, days = self.strategy._parse_session("0930-1600:23456")
        self.assertEqual((start, end), (570, 960))
        self.assertEqual(days, frozenset({2, 3, 4, 5, 6}))

    def test_session_uses_four_hour_bar_open_in_new_york(self) -> None:
        allowed_close = datetime(2026, 7, 6, 20, 0, tzinfo=UTC)
        denied_close = datetime(2026, 7, 6, 16, 0, tzinfo=UTC)
        self.assertTrue(self.strategy._is_entry_time(_TimeBarStub(allowed_close)))
        self.assertFalse(self.strategy._is_entry_time(_TimeBarStub(denied_close)))

    def test_absolute_stop_price_preserves_long_and_short_direction(self) -> None:
        self.assertEqual(self.strategy._stop_trigger_value(100.0, OrderSide.BUY, 1.0), 99.0)
        self.assertEqual(self.strategy._stop_trigger_value(100.0, OrderSide.SELL, 1.0), 101.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package = Path(__file__).parents[1]
        marketplace = json.loads((package / "marketplace.json").read_text())
        defaults = json.loads((package / "configs/default.json").read_text())
        strategy = defaults["strategy"]
        config = TueAdxMacdConfluenceStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            restrict_trading_times=strategy["restrict_trading_times"],
            trading_session=strategy["trading_session"],
            stop_loss_value=strategy["stop_loss_value"],
            adx_length=strategy["adx_length"],
            adx_smoothing=strategy["adx_smoothing"],
            macd_fast_period=strategy["macd_fast_period"],
            macd_slow_period=strategy["macd_slow_period"],
            macd_signal_period=strategy["macd_signal_period"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertIn(str(config.instrument_id), str(config.bar_type))
        self.assertLess(config.macd_fast_period, config.macd_slow_period)
        self.assertTrue(marketplace["version"])

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "tue_adx_macd_confluence_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TueAdxMacdConfluenceStrategy)
        self.assertIs(descriptor.config_cls, TueAdxMacdConfluenceStrategyConfig)


class _TimeBarStub:
    def __init__(self, close_time: datetime) -> None:
        self.ts_event = int(close_time.timestamp() * 1_000_000_000)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.tue_adx_macd_confluence_strategy import strategy as _module
from strategies.tue_adx_macd_confluence_strategy.strategy import TueAdxMacdConfluenceStrategy as _Strategy
from strategies.tue_adx_macd_confluence_strategy.strategy import TueAdxMacdConfluenceStrategyConfig as _Config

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
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "tue-adx-macd-confluence-strategy"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.0005, "max_total_exposure_fraction": 0.0004},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_value": 0.0005},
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061146)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_value"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, restart, reversal and latch behaviour ------------------------------------

from nautilus_trader.model.enums import OrderType as _OrderType

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               ts_event=10**18)


def _order(reduce_only=True, order_type=_OrderType.STOP_MARKET, qty=1.0, closed=False, cid="O-1"):
    return _NS(is_reduce_only=reduce_only, order_type=order_type, is_closed=closed, client_order_id=cid,
               quantity=_NS(as_double=lambda: qty))


def _stub(*, long=False, short=False, avg=100.0, record=True, open_orders=(), inflight=(), signal=None,
          entry_time=True):
    calls = []
    live = {"long": long, "short": short, "open": list(open_orders), "inflight": list(inflight),
            "positions": [_NS(avg_px_open=avg, is_long=long, quantity="QTY")] if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], "instrument_id": _INSTR, "bar_type": "BT"}
    stub = _NS(
        id="S-1", signal_bar_type="BT", config=_NS(**cfg),
        instrument=_NS(make_price=lambda v: round(v, 6), make_qty=lambda v, round_down=True: v),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: live["open"], orders_inflight=lambda **kw: live["inflight"]),
        order_factory=_NS(stop_market=lambda **kw: _NS(kind="stop", closed=False, client_order_id="STOP", **kw)),
        _exit_pending=False, _deferred_entry=None, _protective_stop=None, _entry_order_ids=set(),
        cancel_all_orders=lambda i: calls.append(("cancel_all",)),
        cancel_order=lambda o: calls.append(("cancel", o.client_order_id)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda o: calls.append(("submit", o.order_side, o.trigger_price, o.quantity, o.reduce_only)),
        _enter=lambda side, *a: calls.append(("enter", side)),
        _advance=lambda bar: signal or (False, False, False, False),
        _is_entry_time=lambda bar: entry_time,
        _has_inflight_order=lambda: bool(live["inflight"]),
        unsubscribe_bars=lambda bt: calls.append(("unsubscribe",)),
    )
    for name in ("_restart_guard", "_latch_exit", "_has_pending", "_submit_stop", "_is_flat", "_on_flat",
                 "_cancel_protective_stop"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._stop_trigger_value = _Strategy._stop_trigger_value
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_reduce_only_stop_from_avg_px_open():
    stub, calls, live = _stub(long=True, avg=100.0)
    assert stub._restart_guard(100.0) is False
    d = _v3_preset()["strategy"]["stop_loss_value"]
    assert calls == [("submit", _Side.SELL, 100.0 - d, "QTY", True)]
    stub, calls, live = _stub(short=True, avg=100.0)
    stub._restart_guard(100.0)
    assert calls == [("submit", _Side.BUY, 100.0 + d, "QTY", True)]


def test_working_stop_is_not_duplicated():
    stub, calls, live = _stub(long=True, open_orders=[_order()])
    assert stub._restart_guard(100.0) is False and calls == []


def test_restart_with_crossed_stop_latches_and_blocks_entries():
    d = _v3_preset()["strategy"]["stop_loss_value"]
    stub, calls, live = _stub(long=True, avg=100.0, signal=(True, False, False, False))
    _Strategy.on_bar(stub, _mbar(close=100.0 - d))
    assert calls == [("cancel_all",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["inflight"] = [_order(reduce_only=False)]
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["inflight"] = []
    stub._restart_guard(100.0)
    assert not stub._exit_pending


def test_restart_without_record_latches():
    stub, calls, live = _stub(long=True, record=False)
    assert stub._restart_guard(100.0) is True
    assert calls == [("cancel_all",), ("close", True)]


def test_partial_stop_fill_latches_reduce_only():
    stub, calls, live = _stub(long=True)
    stub._protective_stop = _order(cid="STOP")
    event = _NS(client_order_id="STOP")
    _Strategy.on_order_filled(stub, event)
    assert calls == [("cancel_all",), ("close", True)] and stub._exit_pending


def test_entry_fill_places_reduce_only_stop_for_filled_quantity():
    stub, calls, live = _stub()
    stub._entry_order_ids.add("E-1")
    event = _NS(client_order_id="E-1", order_side=_Side.BUY, last_px=_NS(as_double=lambda: 50.0),
                last_qty=_NS(as_double=lambda: 0.7))
    _Strategy.on_order_filled(stub, event)
    d = _v3_preset()["strategy"]["stop_loss_value"]
    assert calls == [("submit", _Side.SELL, 50.0 - d, 0.7, True)]


def test_reversal_cancels_stop_closes_first_and_defers_entry():
    stub, calls, live = _stub(long=True, open_orders=[_order()], signal=(False, True, False, False))
    stub._protective_stop = _order(cid="STOP")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel", "STOP"), ("close", True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0) and not _entries(calls)


def test_flat_signal_enters_and_pending_blocks():
    stub, calls, live = _stub(signal=(True, False, False, False))
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.BUY)]
    stub, calls, live = _stub(signal=(True, False, False, False), open_orders=[_order(reduce_only=False)])
    _Strategy.on_bar(stub, _mbar())
    assert not _entries(calls)


def test_deferred_entry_opens_only_when_flat_without_pending():
    stub, calls, live = _stub(short=True)
    closed = _NS(instrument_id=_INSTR)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, closed)
    assert not _entries(calls)
    _flat(live)
    live["open"] = [_order()]
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, closed)
    assert not _entries(calls)
    live["open"] = []
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, closed)
    assert _entries(calls) == [("enter", _Side.BUY)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert ("cancel_all",) in calls and ("close", True) in calls


if __name__ == "__main__":
    unittest.main()
