from __future__ import annotations

import unittest

from strategies.three_ten_oscillator_profile.strategy import OscillatorInputs
from strategies.three_ten_oscillator_profile.strategy import oscillator_direction
from strategies.three_ten_oscillator_profile.strategy import split_volume


class ThreeTenOscillatorRulesTest(unittest.TestCase):
    def test_short_rule_keeps_source_contrarian_direction(self) -> None:
        values = OscillatorInputs(
            past_closes=(1.0, 2.0, 3.0, 4.0),
            past_buy_volume=(3.0, 3.0, 3.0),
            past_sell_volume=(1.0, 1.0, 1.0),
            current_buy_volume=6.0,
            current_sell_volume=2.0,
            signal=1.0,
            signal_slope=-0.1,
            macd=1.0,
            macd_slope=0.1,
        )
        self.assertEqual(oscillator_direction(values, lookback=3, signal_bias=0.26, macd_bias=0.8), "SHORT")

    def test_long_rule_only_needs_one_falling_comparison(self) -> None:
        values = OscillatorInputs(
            past_closes=(4.0, 3.0, 4.0, 5.0),
            past_buy_volume=(1.0, 1.0, 1.0),
            past_sell_volume=(2.0, 2.0, 2.0),
            current_buy_volume=1.0,
            current_sell_volume=2.0,
            signal=-0.5,
            signal_slope=-0.1,
            macd=-1.0,
            macd_slope=-0.1,
        )
        self.assertEqual(oscillator_direction(values, lookback=3, signal_bias=0.26, macd_bias=0.8), "LONG")

    def test_insufficient_history_returns_none(self) -> None:
        values = OscillatorInputs((1.0,), (), (), 2.0, 1.0, -1.0, -0.1, 1.0, 0.1)
        self.assertIsNone(oscillator_direction(values, lookback=3, signal_bias=0.26, macd_bias=0.8))

    def test_flat_bar_volume_is_undefined_like_pine(self) -> None:
        self.assertIsNone(split_volume(100.0, 10.0, 10.0, 10.0))
        with self.assertRaisesRegex(ValueError, "high"):
            split_volume(100.0, 9.0, 10.0, 9.5)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_ten_oscillator_profile import strategy as _module
from strategies.three_ten_oscillator_profile.strategy import ThreeTenOscillatorProfile as _Strategy
from strategies.three_ten_oscillator_profile.strategy import ThreeTenOscillatorProfileConfig as _Config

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
    assert event["strategy_slug"] == "three-ten-oscillator-profile"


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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss": 0.001},
    {"take_profit": 0.001},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy fixed quantity 10 -> 10 x median SOLUSDT daily close 75.065 (2026-05-31..2026-08-29).
    c = strategy.config
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(750.65)
    assert "quantity" not in preset["strategy"]
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["benchmark_directionality"] == "long_short"
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

from nautilus_trader.model.enums import OrderType as _OT


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.three_ten_oscillator_profile.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

_INSTR = "X-PERP.BINANCE"


def _order(kind, reduce_only=True):
    return _NS(order_type=kind, is_reduce_only=reduce_only)


def _stub(*, long=False, short=False, avg=100.0, record=True, open_orders=(), inflight=()):
    calls = []
    live = {"long": long, "short": short, "open": list(open_orders), "inflight": list(inflight),
            "positions": [_NS(avg_px_open=avg, is_long=long, quantity="Q")] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=_NS(make_price=lambda p: round(p, 4)),
        config=_NS(instrument_id=_INSTR, stop_loss=0.5, take_profit=0.75),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: live["open"], orders_inflight=lambda **kw: live["inflight"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: bool(live["open"] or live["inflight"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        cancel_order=lambda o: calls.append(("cancel_one",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda o: calls.append(("submit", o)),
        _submit_bracket=lambda d, c: calls.append(("bracket", d, c)) or True,
        order_factory=_NS(
            stop_market=lambda **kw: ("stop", kw["trigger_price"], kw["reduce_only"], kw["order_side"]),
            limit=lambda **kw: ("limit", kw["price"], kw["reduce_only"], kw["order_side"]),
        ),
    )
    for name in ("_latch_exit", "_is_flat", "_restart_guard", "_apply_direction"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_submits_bracket():
    stub, calls, _ = _stub()
    _Strategy._apply_direction(stub, "SHORT", 100.0)
    assert calls == [("bracket", "SHORT", 100.0)]


def test_same_side_and_pending_block_entry():
    stub, calls, _ = _stub(long=True, open_orders=[_order(_OT.STOP_MARKET)])
    _Strategy._apply_direction(stub, "LONG", 100.0)
    stub2, calls2, _ = _stub(inflight=[_order(_OT.MARKET, False)])
    _Strategy._apply_direction(stub2, "LONG", 100.0)
    assert calls == [] and calls2 == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(long=True, open_orders=[_order(_OT.STOP_MARKET)])
    _Strategy._apply_direction(stub, "SHORT", 100.0)
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == ("SHORT", 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still long -> no entry
    assert not [c for c in calls if c[0] == "bracket"]
    live.update(long=False, positions=[], open=[])
    stub._deferred_entry = ("SHORT", 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("bracket", "SHORT", 100.0)


def test_bracket_skipped_when_sizing_rejects():
    submitted = []
    stub = _NS(instrument=_NS(make_price=lambda p: p), config=_NS(take_profit=0.75, stop_loss=0.5),
               _qty=lambda price: None, submit_order_list=submitted.append)
    assert _Strategy._submit_bracket(stub, "LONG", 100.0) is False and submitted == []


def test_bracket_exits_are_reduce_only_and_sized_by_qty():
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.model.objects import Quantity
    from nautilus_trader.test_kit.providers import TestInstrumentProvider
    from nautilus_trader.test_kit.stubs.identifiers import TestIdStubs
    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    lists = []
    stub = _NS(instrument=instrument, config=_NS(take_profit=0.75, stop_loss=0.5, instrument_id=instrument.id),
               _qty=lambda price: Quantity.from_str("0.250"), submit_order_list=lists.append,
               order_factory=OrderFactory(trader_id=TestIdStubs.trader_id(),
                                          strategy_id=TestIdStubs.strategy_id(), clock=TestClock()))
    assert _Strategy._submit_bracket(stub, "LONG", 100.0) is True
    entry, *exits = lists[0].orders
    assert str(entry.quantity) == "0.250" and not entry.is_reduce_only
    assert all(o.is_reduce_only for o in exits)


def test_restart_rebuilds_stop_and_target_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    assert _Strategy._restart_guard(stub, 201.0) is False
    assert calls == [("submit", ("stop", 199.5, True, _Side.SELL)), ("submit", ("limit", 200.75, True, _Side.SELL))]


def test_restart_short_rebuilds_above_fill():
    stub, calls, _ = _stub(short=True, avg=200.0)
    assert _Strategy._restart_guard(stub, 199.0) is False
    assert calls[0] == ("submit", ("stop", 200.5, True, _Side.BUY))


def test_restart_with_resting_stop_does_nothing():
    stub, calls, _ = _stub(long=True, open_orders=[_order(_OT.STOP_MARKET)])
    assert _Strategy._restart_guard(stub, 100.0) is False and calls == []


def test_restart_breached_stop_or_missing_record_latches_close():
    stub, calls, live = _stub(long=True, avg=200.0)
    assert _Strategy._restart_guard(stub, 199.5) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], inflight=[_order(_OT.MARKET)])
    assert _Strategy._restart_guard(stub, 199.0) is True
    live["inflight"] = []
    assert _Strategy._restart_guard(stub, 199.0) is False and not stub._exit_pending
    stub2, calls2, _ = _stub(long=True, record=False)
    assert _Strategy._restart_guard(stub2, 100.0) is True and calls2 == [("cancel",), ("close", True)]


def test_flat_orphan_reduce_only_orders_are_cancelled():
    stub, calls, _ = _stub(open_orders=[_order(_OT.LIMIT)])
    assert _Strategy._restart_guard(stub, 100.0) is False and calls == [("cancel_one",)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    stub.config.bar_type = "BT"
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
