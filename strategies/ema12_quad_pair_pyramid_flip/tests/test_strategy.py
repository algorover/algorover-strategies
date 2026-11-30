import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema12_quad_pair_pyramid_flip import Ema12QuadPairPyramidFlip, Ema12QuadPairPyramidFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + 10:.1f}"),
        low=Price.from_str(f"{close - 10:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema12QuadPairPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_length, 12)

    def test_indicator_path_warms(self) -> None:
        config = Ema12QuadPairPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        strategy = Ema12QuadPairPyramidFlip(config)
        for i in range(260):
            close = 50000.0 + math.sin(i / 3.0) * 120.0
            result = strategy._advance(close, trade=False)
            if result is not None:
                self.assertEqual(len(result), 4)


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema12_quad_pair_pyramid_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema12-quad-pair-pyramid-flip"
INSTRUMENT = "TEST"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return Ema12QuadPairPyramidFlipConfig(**values)


def _sizing_stub(**overrides):
    cfg = dict(_preset()["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0, prior_legs=()):
    snapshot = SimpleNamespace(current_equity=equity or stub.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if prior_legs:
            result = Ema12QuadPairPyramidFlip._qty(stub, price, prior_legs)
        else:
            result = Ema12QuadPairPyramidFlip._qty(stub, price)
    extra = {"exclude_order_ids": tuple(k for k, _ in prior_legs)} if prior_legs else {}
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price, **extra)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 5.0])
def test_v3_sizing_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _sizing_stub(leverage=leverage, max_equivalent_leverage=leverage)
    quantity = _size(stub)
    cfg = stub.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved" and event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(stub, gross=cap)
    elif kind == "reservation":
        result = _size(stub, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_snapshot_and_no_balance_reads():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


# ------------------------------------------------------------------ leg budget


def _leg_notional(cfg) -> float:
    return cfg.initial_capital * cfg.leverage * cfg.order_fraction


def test_v3_static_leg_budget_invariant_holds_for_preset():
    preset = _preset()["strategy"]
    assert (preset["order_fraction"] * preset["max_pyramid_legs"]
            <= preset["max_total_exposure_fraction"] + 1e-9)
    assert preset["max_total_exposure_fraction"] <= 1
    # One more leg of the same size would not fit: the preset is not over capacity.
    with pytest.raises(ValueError):
        Ema12QuadPairPyramidFlip(_config(max_pyramid_legs=5))
    with pytest.raises(ValueError):
        Ema12QuadPairPyramidFlip(_config(order_fraction=0.1))


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = _leg_notional(stub.config)
    legs = _preset()["strategy"]["max_pyramid_legs"]
    quantity = _size(stub, gross=leg * (legs - 1))
    assert float(quantity) == pytest.approx(leg / (100.0 * 2.0), abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    # A reserved (unfilled) leg counts the same as a filled one.
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_same_event_prior_legs_excluded_then_added_back_once(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = _leg_notional(stub.config)
    prior = (("O-1", leg), ("O-2", leg), ("O-3", leg))
    quantity = _size(stub, prior_legs=prior)
    assert quantity is not None
    event = _event(capsys)
    assert event["context"]["reserved_open_order_exposure"] == pytest.approx(3 * leg)
    prior5 = prior + (("O-4", leg),)
    assert _size(stub, prior_legs=prior5) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


class _FakeRuntime:
    """Runtime-like snapshot that reserves every submitted opening order (as the gate does)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.orders: dict[str, float] = {}

    def snapshot(self, portfolio, cache, ids, *, fallback_price, exclude_order_ids=()):
        reserved = sum(n for key, n in self.orders.items() if key not in set(exclude_order_ids))
        return SimpleNamespace(current_equity=self.cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=reserved)

    def gate_ok(self, notional) -> bool:
        cap = self.cfg.initial_capital * self.cfg.max_equivalent_leverage
        return sum(self.orders.values()) + notional <= cap + 1e-6


def _leg_stub():
    stub = _sizing_stub()
    stub.config.instrument_id = INSTRUMENT
    stub._open_legs = 0
    runtime = _FakeRuntime(stub.config)
    submitted = []
    counter = iter(range(1, 100))

    def market(**kw):
        return SimpleNamespace(client_order_id=f"O-{next(counter)}", **kw)

    def submit(order):
        notional = float(order.quantity) * 100.0 * 2.0
        assert runtime.gate_ok(notional), "engine hard gate would deny this leg (OrderDenied)"
        runtime.orders[order.client_order_id] = notional
        submitted.append(order)

    stub.order_factory = SimpleNamespace(market=market)
    stub.submit_order = submit
    stub._qty = MethodType(Ema12QuadPairPyramidFlip._qty, stub)
    stub._submit_legs = MethodType(Ema12QuadPairPyramidFlip._submit_legs, stub)
    return stub, runtime, submitted


def test_v3_same_event_legs_reserved_exactly_once_and_never_denied(capsys):
    stub, runtime, submitted = _leg_stub()
    with patch.object(strategy_module, "account_exposure_snapshot", side_effect=runtime.snapshot):
        stub._submit_legs(OrderSide.BUY, 4, 100.0)
    assert len(submitted) == 4 and stub._open_legs == 4
    assert all(o.order_side == OrderSide.BUY for o in submitted)
    leg = _leg_notional(stub.config)
    assert sum(runtime.orders.values()) == pytest.approx(4 * leg, abs=2.0)


def test_v3_leg_counter_stops_after_last_leg():
    stub, runtime, submitted = _leg_stub()
    stub._open_legs = 3
    with patch.object(strategy_module, "account_exposure_snapshot", side_effect=runtime.snapshot):
        stub._submit_legs(OrderSide.SELL, 4, 100.0)
    assert len(submitted) == 1 and stub._open_legs == 4


# ------------------------------------------------------------------ order path


def _bar_ns(*, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type="signal", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _harness(*, long=False, short=False, avg=100.0, pending=False, signals=None, positions=None,
             open_legs=0):
    calls = []
    state = SimpleNamespace(
        long=long, short=short, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=long, is_short=short, avg_px_open=avg)] if long or short else []),
    )
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="signal", instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0, max_pyramid_legs=4),
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None, _open_legs=open_legs,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.order_side)),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(client_order_id=f"O-{len(calls)}", **kw)),
    )
    for name, value in vars(Ema12QuadPairPyramidFlip).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._advance = lambda close, trade: signals
    stub._qty = Mock(return_value=3.0)
    return stub, calls, state


LONG = (True, False)
SHORT = (False, True)
NONE = (False, False)


def test_v3_flat_multi_pair_signals_open_one_leg_each_with_prior_legs():
    stub, calls, _ = _harness(signals=[LONG, LONG, NONE, LONG])
    stub.on_bar(_bar_ns())
    assert calls == [("submit", OrderSide.BUY)] * 3 and stub._open_legs == 3
    priors = [c.args[1] for c in stub._qty.call_args_list]
    assert [len(p) for p in priors] == [0, 1, 2]
    assert priors[2][1] == ("O-1", 3.0 * 100.0 * 1.0)


def test_v3_same_side_adds_are_bounded_by_max_legs():
    stub, calls, _ = _harness(long=True, open_legs=3, signals=[LONG, LONG])
    stub.on_bar(_bar_ns())
    assert calls == [("submit", OrderSide.BUY)] and stub._open_legs == 4
    stub._qty.reset_mock()
    stub.on_bar(_bar_ns())
    stub._qty.assert_not_called()


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _harness(long=True, open_legs=2, signals=[SHORT, NONE, SHORT, NONE])
    stub.on_bar(_bar_ns(close=100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub._qty.assert_not_called()
    assert stub._deferred_entry == (OrderSide.SELL, 2, 100.0)
    state.long, state.positions = False, []
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[1:] == [("submit", OrderSide.SELL)] * 2
    assert stub._open_legs == 2 and stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_exposed_or_pending():
    stub, calls, _ = _harness(short=True, signals=[LONG, NONE, NONE, NONE])
    stub.on_bar(_bar_ns())
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))  # still short
    stub2, calls2, state2 = _harness(short=True, signals=[LONG, NONE, NONE, NONE])
    stub2.on_bar(_bar_ns())
    state2.short, state2.positions, state2.pending = False, [], True
    stub2.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    stub._qty.assert_not_called()
    stub2._qty.assert_not_called()


def test_v3_no_legs_while_order_pending():
    stub, calls, _ = _harness(pending=True, signals=[LONG, LONG, LONG, LONG])
    stub.on_bar(_bar_ns())
    assert calls == []
    stub._qty.assert_not_called()


def test_v3_stop_from_average_fill_latches_until_flat():
    stub, calls, state = _harness(long=True, avg=100.0, open_legs=3, signals=[LONG, NONE, NONE, NONE])
    stub.on_bar(_bar_ns(low=92.01))
    assert calls == [("submit", OrderSide.BUY)]  # near miss: pyramid keeps adding
    calls.clear()
    stub.on_bar(_bar_ns(low=92.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._open_legs == 0
    stub._qty.reset_mock()
    calls.clear()
    stub.on_bar(_bar_ns())  # still open: keep closing
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_short_stop_uses_actual_average_fill():
    stub, calls, _ = _harness(short=True, avg=100.0, open_legs=4, signals=[NONE] * 4)
    stub.on_bar(_bar_ns(high=107.99))
    assert calls == []
    stub.on_bar(_bar_ns(high=108.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _harness(long=True, positions=[], signals=[NONE] * 4)
    stub.on_bar(_bar_ns())
    assert ("close", INSTRUMENT, True) in calls


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.on_stop()
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.2, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema12QuadPairPyramidFlip(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    Ema12QuadPairPyramidFlip(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "notional_fraction" not in strategy
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    assert profile["benchmark_directionality"] == "long_short"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    # Legacy total notional_fraction 0.30 split over 4 legs.
    assert strategy["order_fraction"] * strategy["max_pyramid_legs"] == pytest.approx(0.30)
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
