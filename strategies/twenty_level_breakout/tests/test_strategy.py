from __future__ import annotations

import unittest

from strategies.twenty_level_breakout.strategy import source_breakout_order
from strategies.twenty_level_breakout.strategy import tick_aligned_exit_prices


class SourceBreakoutRulesTest(unittest.TestCase):
    def test_source_is_long_condition_submits_short(self) -> None:
        order = source_breakout_order(100.009, rsi=41.0, ema=99.0)
        self.assertIsNotNone(order)
        assert order is not None
        self.assertEqual(order.side, "SELL")
        self.assertAlmostEqual(order.entry, 100.002)
        self.assertAlmostEqual(order.take_profit, 99.99)
        self.assertAlmostEqual(order.stop_loss, 100.02)

    def test_rsi_and_ema_filters_are_both_required(self) -> None:
        self.assertIsNone(source_breakout_order(100.009, rsi=40.0, ema=99.0))
        self.assertIsNone(source_breakout_order(100.009, rsi=50.0, ema=101.0))

    def test_source_long_branch_is_unreachable_after_floor(self) -> None:
        for close in (1.001, 100.009, 99999.999):
            order = source_breakout_order(close, rsi=100.0, ema=0.1)
            self.assertNotEqual(order.side if order else None, "BUY")

    def test_non_positive_close_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            source_breakout_order(0.0, rsi=50.0, ema=1.0)

    def test_exit_prices_round_away_from_market_tick(self) -> None:
        setup = source_breakout_order(100.009, rsi=50.0, ema=99.0)
        assert setup is not None
        take_profit, stop_loss = tick_aligned_exit_prices(
            setup,
            reference_price=100.009,
            tick_size=0.1,
        )
        self.assertAlmostEqual(take_profit, 99.9)
        self.assertAlmostEqual(stop_loss, 100.1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.twenty_level_breakout import strategy as _module
from strategies.twenty_level_breakout.strategy import TwentyLevelBreakout as _Strategy
from strategies.twenty_level_breakout.strategy import TwentyLevelBreakoutConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "twenty-level-breakout"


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
    # Source sizing mapping: fixed 1 SOL at the SOLUSDT 1d median close 75.065 (2026-05-22..2026-08-20)
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(75.065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "stop_orders": [],
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: ([1] if live["pending"] else []) + live["stop_orders"],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from nautilus_trader.model.enums import OrderType as _OrderType


def _s(**kw):
    ind = lambda value: _NS(update_raw=lambda v: None, initialized=True, value=value)
    stub, calls, live = _stub(methods=("_has_protective_stop",), rsi=ind(0.6), ema=ind(99.0), **kw)
    stub._submit_bracket = lambda setup, close: calls.append(("enter", _Side.SELL if setup.side == "SELL" else _Side.BUY))
    return stub, calls, live


def _run(stub, close=100.009):
    _Strategy._process_bar(stub, _mbar(high=close + 0.01, low=close - 0.01, close=close), allow_orders=True)


def _stop_order():
    return _NS(order_type=_OrderType.STOP_MARKET, is_reduce_only=True)


def test_source_is_long_setup_submits_short_bracket_when_flat():
    stub, calls, _ = _s()
    _run(stub)
    assert calls == [("enter", _Side.SELL)]


def test_position_protected_by_resting_reduce_only_stop_is_kept():
    stub, calls, live = _s(short=True)
    live["stop_orders"].append(_stop_order())
    _run(stub)
    assert calls == []


def test_restart_position_without_stop_order_latches_reduce_only_close():
    stub, calls, live = _s(short=True)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.SELL)


def test_non_reduce_only_stop_does_not_count_as_protection():
    stub, calls, live = _s(short=True)
    live["stop_orders"].append(_NS(order_type=_OrderType.STOP_MARKET, is_reduce_only=False))
    _run(stub)
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(pending=True)
    _run(stub)
    assert calls == []


def test_bracket_children_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.identifiers import InstrumentId, StrategyId, TraderId
    from nautilus_trader.model.objects import Price, Quantity

    factory = OrderFactory(TraderId("T-1"), StrategyId("S-1"), TestClock())
    orders = factory.bracket(
        instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"), order_side=_Side.SELL,
        quantity=Quantity.from_str("1"), entry_order_type=_OrderType.MARKET,
        tp_order_type=_OrderType.LIMIT, tp_price=Price.from_str("99.9"), tp_post_only=False,
        sl_order_type=_OrderType.STOP_MARKET, sl_trigger_price=Price.from_str("100.1"),
    ).orders
    assert [o.is_reduce_only for o in orders if o.order_type != _OrderType.MARKET] == [True, True]


def test_fixed_quantity_mapping_uses_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 75.065 / (100000.0 * 10.0))


if __name__ == "__main__":
    unittest.main()
