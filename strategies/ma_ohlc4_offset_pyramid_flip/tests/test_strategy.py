import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ma_ohlc4_offset_pyramid_flip import (
    MaOhlc4OffsetPyramidFlip,
    MaOhlc4OffsetPyramidFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MaOhlc4OffsetPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.ma_length, 3)

    def test_ma_value_smoke(self) -> None:
        strategy = MaOhlc4OffsetPyramidFlip(
            MaOhlc4OffsetPyramidFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(10):
            bar = _bar(50_000.0 + i, i)
            strategy._append_ohlc4(bar)
            value = strategy._ma_value(bar)
            if i >= 2:
                self.assertIsNotNone(value)


if __name__ == "__main__":
    unittest.main()


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide, PositionSide

from strategies.ma_ohlc4_offset_pyramid_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ma-ohlc4-offset-pyramid-flip"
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
    return MaOhlc4OffsetPyramidFlipConfig(**values)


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
            result = MaOhlc4OffsetPyramidFlip._qty(stub, price, prior_legs)
        else:
            result = MaOhlc4OffsetPyramidFlip._qty(stub, price)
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
    assert preset["order_fraction"] * 3 <= preset["max_total_exposure_fraction"] + 1e-9
    assert preset["max_total_exposure_fraction"] <= 1
    with pytest.raises(ValueError):
        MaOhlc4OffsetPyramidFlip(_config(order_fraction=0.13))
    with pytest.raises(ValueError):
        MaOhlc4OffsetPyramidFlip(_config(max_pyramid_legs=4))


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = _leg_notional(stub.config)
    quantity = _size(stub, gross=leg * 2)
    assert float(quantity) == pytest.approx(leg / (100.0 * 2.0), abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * 3) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    # A reserved (unfilled) leg counts the same as a filled one.
    assert _size(stub, gross=leg * 2, reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_same_event_prior_legs_excluded_then_added_back_once(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = _leg_notional(stub.config)
    quantity = _size(stub, prior_legs=(("O-1", leg), ("O-2", leg)))
    assert quantity is not None
    event = _event(capsys)
    assert event["context"]["reserved_open_order_exposure"] == pytest.approx(2 * leg)
    assert _size(stub, prior_legs=(("O-1", leg), ("O-2", leg), ("O-3", leg))) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


# ------------------------------------------------------------------ order path


def _bar_ns(*, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type="signal", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _position(side, avg, quantity):
    return SimpleNamespace(
        side=PositionSide.LONG if side > 0 else PositionSide.SHORT,
        is_long=side > 0, is_short=side < 0, avg_px_open=avg,
        quantity=SimpleNamespace(as_double=lambda: quantity),
    )


def _harness(*, side=0, avg=100.0, legs=0, pending=False, positions=None, ma=100.0, runtime=None):
    calls = []
    real = _config()
    cfg = SimpleNamespace(**{f: getattr(real, f) for f in real.__struct_fields__})
    leg_qty = _leg_notional(cfg) / avg
    state = SimpleNamespace(
        long=side > 0, short=side < 0, pending=pending,
        positions=positions if positions is not None else (
            [_position(side, avg, leg_qty * legs)] if side else []),
    )
    counter = iter(range(1, 100))
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="signal", config=cfg,
        instrument=SimpleNamespace(
            multiplier=1.0,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw)),
        portfolio=SimpleNamespace(is_net_long=lambda i: state.long, is_net_short=lambda i: state.short),
        cache=SimpleNamespace(positions_open=lambda **kw: list(state.positions),
                              orders_open=lambda **kw: [object()] if state.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.order_side)),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(client_order_id=f"O-{next(counter)}", **kw)),
    )
    stub.config.instrument_id = INSTRUMENT
    for name, value in vars(MaOhlc4OffsetPyramidFlip).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._ma_value = lambda bar: ma
    stub._append_ohlc4 = lambda bar: None
    stub._qty = Mock(return_value=3.0)
    return stub, calls, state


def test_v3_flat_bar_touching_all_levels_submits_three_legs_with_prior_legs():
    stub, calls, _ = _harness()
    stub.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls == [("submit", OrderSide.BUY)] * 3
    priors = [c.args[1] for c in stub._qty.call_args_list]
    assert [len(p) for p in priors] == [0, 1, 2]
    assert priors[2][1] == ("O-2", 3.0 * 90.0 * 1.0)


def test_v3_existing_legs_counted_from_position_and_bounded():
    stub, calls, _ = _harness(side=1, avg=90.0, legs=1)
    stub.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls == [("submit", OrderSide.BUY)] * 2
    stub3, calls3, _ = _harness(side=1, avg=90.0, legs=3)
    stub3.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls3 == []
    stub3._qty.assert_not_called()


def test_v3_short_leg_added_from_position_count():
    stub, calls, _ = _harness(side=-1, avg=108.0, legs=1)
    stub.on_bar(_bar_ns(low=101.0, high=111.0, close=108.0))
    # One short leg held; short level 2 (110) touched adds exactly one leg.
    assert calls == [("submit", OrderSide.SELL)]


def test_v3_mid_ma_take_profit_closes_reduce_only_without_entry():
    stub, calls, _ = _harness(side=1, legs=2, ma=100.0)
    stub.on_bar(_bar_ns(low=96.0, high=100.0, close=99.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub._qty.assert_not_called()


def test_v3_no_legs_while_order_pending():
    stub, calls, _ = _harness(pending=True)
    stub.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls == []
    stub._qty.assert_not_called()


def test_v3_stop_from_average_fill_latches_until_flat():
    stub, calls, state = _harness(side=1, avg=100.0, legs=1, ma=200.0)
    stub.on_bar(_bar_ns(low=90.01, high=95.0, close=92.0))
    assert ("cancel", INSTRUMENT) not in calls  # near miss
    calls.clear()
    stub._qty.reset_mock()
    stub.on_bar(_bar_ns(low=90.0, high=95.0, close=92.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    calls.clear()
    stub.on_bar(_bar_ns(low=99.0, high=101.0, close=100.0))  # still open: keep closing
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state.long, state.positions, state.pending = False, [], True
    calls.clear()
    stub.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls == [("cancel", INSTRUMENT)] and stub._exit_pending is True
    state.pending = False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_short_stop_uses_actual_average_fill():
    stub, calls, _ = _harness(side=-1, avg=100.0, legs=3, ma=50.0)
    stub.on_bar(_bar_ns(high=109.99, low=105.0, close=108.0))
    assert calls == []
    stub.on_bar(_bar_ns(high=110.0, low=105.0, close=108.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_restart_position_without_state_is_protected_from_average_fill():
    # A fresh instance (no in-memory state) finds an open position: the stop is rebuilt
    # from avg_px_open alone and closes reduce-only through the latch.
    stub, calls, _ = _harness(side=1, avg=100.0, legs=2, ma=200.0)
    assert stub._exit_pending is False
    stub.on_bar(_bar_ns(low=89.0, high=95.0, close=90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _harness(side=1, positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", INSTRUMENT, True) in calls
    stub._qty.assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(side=1, legs=1)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.on_stop()
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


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


def test_v3_same_event_legs_reserved_exactly_once_and_never_denied(capsys):
    stub, calls, _ = _harness()
    stub.instrument = SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                      make_qty=lambda raw, round_down: int(raw * 100) / 100)
    runtime = _FakeRuntime(stub.config)

    def submit(order):
        notional = float(order.quantity) * 90.0 * 2.0
        assert runtime.gate_ok(notional), "engine hard gate would deny this leg (OrderDenied)"
        runtime.orders[order.client_order_id] = notional
        calls.append(("submit", order.order_side))

    stub.submit_order = submit
    stub._qty = MethodType(MaOhlc4OffsetPyramidFlip._qty, stub)
    with patch.object(strategy_module, "account_exposure_snapshot", side_effect=runtime.snapshot):
        stub.on_bar(_bar_ns(low=84.0, high=99.0, close=90.0))
    assert calls == [("submit", OrderSide.BUY)] * 3
    assert sum(runtime.orders.values()) == pytest.approx(3 * _leg_notional(stub.config), abs=10.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.2, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MaOhlc4OffsetPyramidFlip(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    MaOhlc4OffsetPyramidFlip(_config())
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
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    # Legacy total notional_fraction 0.30 split over 3 legs.
    assert strategy["order_fraction"] * 3 == pytest.approx(0.30)
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
