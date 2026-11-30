from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import (
    SignalSnapshot,
)
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import (
    ThreeMovingAverageSwingIntervalReversalStrategy,
)
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import (
    ThreeMovingAverageSwingIntervalReversalStrategyConfig,
)
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import (
    evaluate_entry_signals,
)


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> ThreeMovingAverageSwingIntervalReversalStrategyConfig:
    """Build explicit FMZ defaults without coupling the preset to source defaults."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "signal_bias": 0.26,
        "macd_bias": 0.7,
        "short_lookback": 3,
        "long_lookback": 6,
        "take_profit": 2.0,
        "stop_loss": 0.7,
        "warmup_days": 3,
    }
    values.update(overrides)
    return ThreeMovingAverageSwingIntervalReversalStrategyConfig(**values)


class ThreeMovingAverageSwingIntervalReversalStrategyTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct(self) -> None:
        config = make_config()
        strategy = ThreeMovingAverageSwingIntervalReversalStrategy(config)
        self.assertEqual(config.signal_bias, 0.26)
        self.assertEqual(config.macd_bias, 0.7)
        self.assertEqual(config.short_lookback, 3)
        self.assertEqual(config.long_lookback, 6)
        self.assertEqual(config.take_profit, 2.0)
        self.assertEqual(config.stop_loss, 0.7)
        self.assertEqual(config.warmup_days, 3)
        self.assertIsNotNone(strategy)

    def test_first_long_rule_preserves_oversold_reversal_direction(self) -> None:
        snapshot = evaluate_entry_signals(
            volume_has_buyer_bias=False,
            rsi=40.0,
            prior_rsi=37.0,
            rsi_slope=2.0,
            signal=0.1,
            signal_bias=0.26,
            signal_slope=-0.1,
            macd=-0.2,
            macd_bias=0.7,
            macd_slope=-0.1,
            open_=99.0,
            close=100.0,
        )
        self.assertEqual(snapshot, SignalSnapshot(True, False, False))
        self.assertEqual(snapshot.requested_side, OrderSide.BUY)

    def test_second_long_rule_preserves_balanced_rsi_direction(self) -> None:
        snapshot = evaluate_entry_signals(
            volume_has_buyer_bias=True,
            rsi=50.0,
            prior_rsi=49.0,
            rsi_slope=1.0,
            signal=0.4,
            signal_bias=0.26,
            signal_slope=0.1,
            macd=0.5,
            macd_bias=0.7,
            macd_slope=0.1,
            open_=100.0,
            close=99.0,
        )
        self.assertEqual(snapshot, SignalSnapshot(False, True, False))
        self.assertEqual(snapshot.requested_side, OrderSide.BUY)

    def test_short_rule_and_source_statement_order_are_preserved(self) -> None:
        snapshot = evaluate_entry_signals(
            volume_has_buyer_bias=True,
            rsi=50.0,
            prior_rsi=49.0,
            rsi_slope=2.0,
            signal=0.4,
            signal_bias=0.26,
            signal_slope=0.1,
            macd=0.8,
            macd_bias=0.7,
            macd_slope=0.1,
            open_=100.0,
            close=101.0,
        )
        self.assertEqual(snapshot, SignalSnapshot(False, True, True))
        self.assertEqual(snapshot.requested_side, OrderSide.SELL)

    def test_insufficient_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ThreeMovingAverageSwingIntervalReversalStrategy(make_config(warmup_days=2))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = ThreeMovingAverageSwingIntervalReversalStrategyConfig(**values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.take_profit, 0.0)
        self.assertGreater(config.stop_loss, 0.0)
        self.assertIsInstance(
            ThreeMovingAverageSwingIntervalReversalStrategy(config),
            ThreeMovingAverageSwingIntervalReversalStrategy,
        )

    def test_discovery_resolves_new_package(self) -> None:
        descriptor = resolve_strategy("three_moving_average_swing_interval_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(
            descriptor.strategy_cls,
            ThreeMovingAverageSwingIntervalReversalStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            ThreeMovingAverageSwingIntervalReversalStrategyConfig,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_moving_average_swing_interval_reversal_strategy import strategy as _module
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import ThreeMovingAverageSwingIntervalReversalStrategy as _Strategy
from strategies.three_moving_average_swing_interval_reversal_strategy.strategy import ThreeMovingAverageSwingIntervalReversalStrategyConfig as _Config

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
    assert event["strategy_slug"] == "three-moving-average-swing-interval-reversal-strategy"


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
    # Legacy fixed quantity 1 -> 1 x median HYPEUSDT daily close 61.133 (2026-05-22..2026-08-20).
    c = strategy.config
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(61.133)
    assert "quantity" not in preset["strategy"]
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

_INSTR = "X-PERP.BINANCE"


def _order(kind, reduce_only=True):
    return _NS(order_type=kind, is_reduce_only=reduce_only)


def _stub(*, net=0.0, avg=100.0, record=True, open_orders=(), inflight=(), qty="Q"):
    calls = []
    counter = iter(range(1, 100))
    live = {"net": net, "open": list(open_orders), "inflight": list(inflight), "orders": {},
            "positions": [_NS(avg_px_open=avg, is_long=net > 0, quantity="P")] if net and record else []}

    def factory(kind):
        def make(**kw):
            o = _NS(kind=kind, client_order_id=f"O-{next(counter)}", **kw)
            return o
        return make

    stub = _NS(
        id="S-1", instrument=_NS(make_price=lambda p: round(p, 4)),
        config=_NS(instrument_id=_INSTR, stop_loss=0.7, take_profit=2.0),
        portfolio=_NS(net_position=lambda i: live["net"]),
        cache=_NS(positions_open=lambda **kw: live["positions"], orders_open=lambda **kw: live["open"],
                  orders_inflight=lambda **kw: live["inflight"], order=lambda cid: live["orders"].get(cid),
                  instrument=lambda i: _NS(make_price=lambda p: round(p, 4))),
        _exit_pending=False, _deferred_entry=None, _entry_sides={}, _exit_order_ids=set(),
        _qty=lambda price: qty,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        cancel_order=lambda o: calls.append(("cancel_one",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda o: calls.append(("submit", o)),
        order_factory=_NS(market=factory("market"), limit=factory("limit"), stop_market=factory("stop")),
    )
    for name in ("_latch_exit", "_is_flat", "_has_pending", "_restart_guard", "_submit_entry",
                 "_open", "_submit_exits", "_cancel_exit_orders"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _submitted(calls):
    return [c[1] for c in calls if c[0] == "submit"]


def test_flat_signal_opens_managed_size_entry():
    stub, calls, _ = _stub()
    _Strategy._submit_entry(stub, _Side.BUY, 50.0)
    [order] = _submitted(calls)
    assert order.kind == "market" and order.quantity == "Q" and order.order_side == _Side.BUY
    assert stub._entry_sides == {order.client_order_id: _Side.BUY}


def test_sizing_rejection_submits_nothing():
    stub, calls, _ = _stub(qty=None)
    _Strategy._submit_entry(stub, _Side.BUY, 50.0)
    assert calls == [] and stub._entry_sides == {}


def test_same_side_or_pending_entry_blocks_second_entry():
    stub, calls, _ = _stub(net=1.0)
    _Strategy._submit_entry(stub, _Side.BUY, 50.0)
    stub2, calls2, _ = _stub()
    stub2._entry_sides["O-x"] = _Side.BUY
    _Strategy._submit_entry(stub2, _Side.SELL, 50.0)
    assert calls == [] and calls2 == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(net=1.0)
    _Strategy._submit_entry(stub, _Side.SELL, 50.0)
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.SELL, 50.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still open -> no entry
    assert not _submitted(calls)
    live.update(net=0.0, positions=[])
    stub._deferred_entry = (_Side.SELL, 50.0)
    live["inflight"] = [_order(_OT.MARKET)]
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _submitted(calls)
    live["inflight"] = []
    stub._deferred_entry = (_Side.SELL, 50.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    [order] = _submitted(calls)
    assert order.kind == "market" and order.order_side == _Side.SELL


def test_entry_fill_places_reduce_only_exits_sized_from_fill():
    stub, calls, live = _stub()
    stub._entry_sides["E-1"] = _Side.BUY
    live["orders"]["E-1"] = _NS(is_closed=True, filled_qty="F", avg_px=50.0)
    _Strategy.on_order_filled(stub, _NS(client_order_id="E-1", last_px=_NS(as_double=lambda: 49.0), last_qty="L"))
    tp, sl = _submitted(calls)
    assert (tp.kind, tp.price, tp.quantity, tp.reduce_only, tp.order_side) == ("limit", 52.0, "F", True, _Side.SELL)
    assert (sl.kind, sl.trigger_price, sl.quantity, sl.reduce_only) == ("stop", 49.3, "F", True)
    assert stub._exit_order_ids == {tp.client_order_id, sl.client_order_id}


def test_partial_entry_fill_waits_for_complete_fill():
    stub, calls, live = _stub()
    stub._entry_sides["E-1"] = _Side.BUY
    live["orders"]["E-1"] = _NS(is_closed=False)
    _Strategy.on_order_filled(stub, _NS(client_order_id="E-1"))
    assert calls == [] and "E-1" in stub._entry_sides


def test_restart_rebuilds_stop_and_target_from_avg_px_open():
    stub, calls, _ = _stub(net=-1.0, avg=60.0)
    assert _Strategy._restart_guard(stub, 59.0) is False
    tp, sl = _submitted(calls)
    assert (tp.price, sl.trigger_price, sl.order_side, sl.reduce_only, sl.quantity) == (58.0, 60.7, _Side.BUY, True, "P")


def test_restart_with_resting_stop_does_nothing():
    stub, calls, _ = _stub(net=1.0, open_orders=[_order(_OT.STOP_MARKET)])
    assert _Strategy._restart_guard(stub, 100.0) is False and calls == []


def test_restart_breached_stop_or_missing_record_latches_close():
    stub, calls, live = _stub(net=1.0, avg=60.0)
    assert _Strategy._restart_guard(stub, 59.3) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _Strategy._submit_entry(stub, _Side.BUY, 50.0)  # no entry while latched
    assert not _submitted(calls)
    live.update(net=0.0, positions=[], inflight=[_order(_OT.MARKET)])
    assert _Strategy._restart_guard(stub, 59.0) is True
    live["inflight"] = []
    assert _Strategy._restart_guard(stub, 59.0) is False and not stub._exit_pending
    stub2, calls2, _ = _stub(net=1.0, record=False)
    assert _Strategy._restart_guard(stub2, 100.0) is True and calls2 == [("cancel",), ("close", True)]


def test_flat_orphan_reduce_only_orders_are_cancelled():
    stub, calls, _ = _stub(open_orders=[_order(_OT.LIMIT)])
    assert _Strategy._restart_guard(stub, 100.0) is False and calls == [("cancel_one",)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(net=1.0)
    stub.config.bar_type = "BT"
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
