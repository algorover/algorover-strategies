from __future__ import annotations

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cross_rsi_divergence import EmaCrossRsiDivergence
from strategies.ema_cross_rsi_divergence import EmaCrossRsiDivergenceConfig
from strategies.ema_cross_rsi_divergence.strategy import SignalState
from strategies.ema_cross_rsi_divergence.strategy import signal_actions


def state(**overrides: float) -> SignalState:
    """Return a complete signal state with individually overridable values."""
    values = {
        "close": 100.0,
        "ema5": 100.0,
        "ema10": 100.0,
        "ema13": 100.0,
        "ema26": 100.0,
        "rsi": 50.0,
    }
    values.update(overrides)
    return SignalState(**values)


class SignalTests(unittest.TestCase):
    def test_ema_cross_entries_keep_source_direction(self) -> None:
        long_actions = signal_actions(
            state(ema13=99.0, ema26=100.0),
            state(close=100.0, ema13=101.0, ema26=100.0),
        )
        short_actions = signal_actions(
            state(ema13=101.0, ema26=100.0),
            state(close=100.0, ema13=99.0, ema26=100.0),
        )
        self.assertEqual(long_actions[0].entry_id, "Long")
        self.assertEqual(long_actions[0].side, OrderSide.BUY)
        self.assertEqual(short_actions[0].entry_id, "Short")
        self.assertEqual(short_actions[0].side, OrderSide.SELL)

    def test_source_close_action_requires_both_crossovers(self) -> None:
        actions = signal_actions(
            state(close=99.0, ema13=99.0, ema26=100.0),
            state(close=102.0, ema13=101.0, ema26=100.0),
        )
        self.assertEqual(
            [(action.kind, action.entry_id) for action in actions[:2]],
            [("entry", "Long"), ("close", "Long")],
        )

    def test_bullish_divergence_is_a_dual_crossunder(self) -> None:
        actions = signal_actions(
            state(close=101.0, ema13=100.0, rsi=31.0),
            state(close=99.0, ema13=100.0, rsi=29.0),
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].entry_id, "Bullish Divergence")
        self.assertEqual(actions[0].side, OrderSide.BUY)

    def test_bearish_divergence_is_a_dual_crossover(self) -> None:
        actions = signal_actions(
            state(close=99.0, ema13=100.0, rsi=69.0),
            state(close=101.0, ema13=100.0, rsi=71.0),
        )
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].entry_id, "Bearish Divergence")
        self.assertEqual(actions[0].side, OrderSide.SELL)

    def test_additional_buy_uses_same_bar_trend_emas(self) -> None:
        actions = signal_actions(
            state(close=101.0, ema13=99.0, ema26=100.0, rsi=29.0),
            state(
                close=102.0,
                ema5=100.0,
                ema10=101.0,
                ema13=101.5,
                ema26=101.0,
                rsi=29.0,
            ),
        )
        self.assertEqual([action.entry_id for action in actions], ["Long", "Buy"])


class PackageTests(unittest.TestCase):
    def make_config(self) -> EmaCrossRsiDivergenceConfig:
        """Return a config using the source defaults and two-hour bars."""
        return EmaCrossRsiDivergenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"
            ),
        )

    def test_fmz_defaults_are_represented(self) -> None:
        config = self.make_config()
        self.assertEqual(config.trend_fast_period, 5)
        self.assertEqual(config.trend_slow_period, 10)
        self.assertEqual(config.fast_ema_period, 13)
        self.assertEqual(config.slow_ema_period, 26)
        self.assertEqual(config.rsi_period, 7)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.order_fraction, 0.639246)
        self.assertEqual(config.warmup_days, 3)

    def test_package_discovery_exposes_exactly_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy(
            "ema_cross_rsi_divergence",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaCrossRsiDivergence)
        self.assertIs(descriptor.config_cls, EmaCrossRsiDivergenceConfig)

    def test_strategy_constructs_with_compiled_indicators(self) -> None:
        strategy = EmaCrossRsiDivergence(self.make_config())
        self.assertEqual(strategy.trend_fast_ema.period, 5)
        self.assertEqual(strategy.trend_slow_ema.period, 10)
        self.assertEqual(strategy.fast_ema.period, 13)
        self.assertEqual(strategy.slow_ema.period, 26)
        self.assertEqual(strategy.rsi.period, 7)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from types import FunctionType as _FunctionType
from types import MethodType, SimpleNamespace
from unittest.mock import Mock as _Mock
from unittest.mock import patch

import pytest

from strategies.ema_cross_rsi_divergence import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossRsiDivergence
V3_CONFIG = strategy_module.EmaCrossRsiDivergenceConfig
SIZING = V3_CLASS._qty
SLUG = "ema-cross-rsi-divergence"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.0005},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert manifest["execution_profile"]["shorting_supported"] is True


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _ready():
    return SimpleNamespace(update_raw=lambda value: None)


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), actions=()):
    calls = []
    state = SimpleNamespace(long=long, short=short, positions=[], orders=list(open_orders))
    if long or short:
        state.positions.append(
            SimpleNamespace(quantity=1.0, is_long=long, is_short=short, avg_px_open=avg)
        )
    cfg = {**_preset()["strategy"], "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        trend_fast_ema=_ready(), trend_slow_ema=_ready(), fast_ema=_ready(), slow_ema=_ready(),
        rsi=_ready(),
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    stub._previous_state = state_obj()
    stub._active_entry_id = None
    stub._exit_pending = False
    stub._pending_reversal = None
    stub._indicator_state = lambda close: state_obj(close=close)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    patcher = patch.object(strategy_module, "signal_actions", lambda *a, **k: tuple(actions))
    patcher.start()
    return stub, calls, state, patcher


def state_obj(**overrides):
    return state(**overrides)


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long = state.short = False
    state.positions = []


BUY = strategy_module.SignalAction("entry", "Long", OrderSide.BUY)
SELL = strategy_module.SignalAction("entry", "Short", OrderSide.SELL)


def test_v3_flat_entry_sizes_once_and_pending_blocks():
    stub, calls, _, patcher = _harness(actions=[SELL])
    try:
        stub.on_bar(_v3_bar(close=105.0))
        getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
        submitted = _submitted(calls)
        assert len(submitted) == 1 and submitted[0].order_side == OrderSide.SELL
        assert stub._active_entry_id == "Short"
    finally:
        patcher.stop()
    stub2, calls2, _, patcher2 = _harness(open_orders=[object()], actions=[BUY])
    try:
        stub2.on_bar(_v3_bar())
        getattr(stub2, SIZING.__name__).assert_not_called()
        assert calls2 == []
    finally:
        patcher2.stop()


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state, patcher = _harness(short=True, avg=104.0, actions=[BUY])
    try:
        stub.on_bar(_v3_bar(high=106.0, close=105.0))
        assert calls == [("close", "TEST", True)]
        getattr(stub, SIZING.__name__).assert_not_called()
        assert stub._pending_reversal == (OrderSide.BUY, "Long", 105.0)
        stub.on_order_canceled(object())
        getattr(stub, SIZING.__name__).assert_not_called()
        _flatten(state)
        state.orders = [object()]
        stub.on_position_closed(object())
        getattr(stub, SIZING.__name__).assert_not_called()
        state.orders = []
        stub.on_position_closed(object())
        getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
        submitted = _submitted(calls)
        assert len(submitted) == 1 and submitted[0].order_side == OrderSide.BUY
        assert not getattr(submitted[0], "reduce_only", False)
        assert stub._pending_reversal is None and stub._active_entry_id == "Long"
    finally:
        patcher.stop()


def test_v3_stale_reversal_is_dropped_on_next_bar():
    stub, calls, state, patcher = _harness(long=True, actions=[SELL])
    try:
        stub.on_bar(_v3_bar(close=101.0))
        assert stub._pending_reversal == (OrderSide.SELL, "Short", 101.0)
    finally:
        patcher.stop()
    with patch.object(strategy_module, "signal_actions", lambda *a, **k: ()):
        stub.on_bar(_v3_bar(close=101.0))
    assert stub._pending_reversal is None
    _flatten(state)
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_long_stop_at_boundary_latches_until_flat():
    stub, calls, state, patcher = _harness(long=True, avg=100.0, actions=[BUY])
    try:
        pct = stub.config.stop_loss_pct
        stub.on_bar(_v3_bar(low=100.0 - pct))
        assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
        assert stub._exit_pending is True
        calls.clear()
        stub.on_bar(_v3_bar(low=100.0))
        assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
        _flatten(state)
        state.orders = [object()]
        calls.clear()
        stub.on_bar(_v3_bar())
        assert calls == [("cancel_all", "TEST")] and stub._exit_pending is True
        getattr(stub, SIZING.__name__).assert_not_called()
        state.orders = []
        stub.on_bar(_v3_bar(close=105.0))
        # Once actually flat with nothing pending the latch releases and signals resume.
        assert stub._exit_pending is False
        getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
    finally:
        patcher.stop()


def test_v3_short_stop_closes_reduce_only_and_near_miss_does_not():
    stub, calls, _, patcher = _harness(short=True, avg=100.0)
    try:
        pct = stub.config.stop_loss_pct
        stub.on_bar(_v3_bar(low=95.0, high=100.0 + pct - 0.01))
        assert calls == []
        stub.on_bar(_v3_bar(low=95.0, high=100.0 + pct))
        assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    finally:
        patcher.stop()


def test_v3_restart_position_without_state_is_protected_by_fill_stop():
    """A position found after a restart has no strategy state; the stop derives from avg_px_open."""
    stub, calls, _, patcher = _harness(short=True, avg=200.0)
    try:
        pct = stub.config.stop_loss_pct
        stub.on_bar(_v3_bar(low=200.0, high=200.0 * (100.0 + pct) / 100.0))
        assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
        getattr(stub, SIZING.__name__).assert_not_called()
    finally:
        patcher.stop()


def test_v3_shutdown_drops_reversal_and_closes_reduce_only():
    stub, calls, _, patcher = _harness(long=True)
    patcher.stop()
    stub._pending_reversal = (OrderSide.SELL, "Short", 100.0)
    stub.on_stop()
    assert stub._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
