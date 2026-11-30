from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema23_ema50_crossover.strategy import Ema23Ema50Crossover
from strategies.ema23_ema50_crossover.strategy import Ema23Ema50CrossoverConfig
from strategies.ema23_ema50_crossover.strategy import PositionState
from strategies.ema23_ema50_crossover.strategy import select_signal_action
from strategies.ema23_ema50_crossover.strategy import SignalAction


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> Ema23Ema50CrossoverConfig:
    """Build a strategy configuration with source-compatible defaults."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return Ema23Ema50CrossoverConfig(**values)


def action(**overrides) -> SignalAction | None:
    """Evaluate one bar using a neutral non-signal baseline."""
    values = {
        "position": PositionState.FLAT,
        "previous_fast": 99.0,
        "previous_slow": 100.0,
        "current_fast": 99.0,
        "current_slow": 100.0,
        "high": 100.0,
        "low": 99.0,
        "close": 99.5,
        "entry_price": None,
        "long_take_profit_multiplier": 1.60,
        "short_take_profit_multiplier": 0.75,
    }
    values.update(overrides)
    return select_signal_action(**values)


class Ema23Ema50CrossoverTests(unittest.TestCase):
    def test_crossovers_preserve_both_entry_directions(self) -> None:
        self.assertEqual(
            action(current_fast=101.0, current_slow=100.0, close=101.0, high=102.0),
            SignalAction.BUY,
        )
        self.assertEqual(
            action(
                previous_fast=101.0,
                current_fast=99.0,
                current_slow=100.0,
                close=99.0,
                low=98.0,
            ),
            SignalAction.SELL,
        )

    def test_flat_strategy_reenters_an_active_trend(self) -> None:
        self.assertEqual(
            action(
                previous_fast=101.0,
                current_fast=102.0,
                current_slow=100.0,
                close=101.0,
                high=102.0,
            ),
            SignalAction.BUY,
        )
        self.assertEqual(
            action(close=99.0, low=98.0),
            SignalAction.SELL,
        )

    def test_ema_stop_conditions_close_matching_positions(self) -> None:
        self.assertEqual(
            action(
                position=PositionState.LONG,
                previous_fast=101.0,
                current_fast=101.0,
                entry_price=100.0,
                close=99.0,
                low=98.0,
            ),
            SignalAction.CLOSE,
        )
        self.assertEqual(
            action(
                position=PositionState.SHORT,
                previous_fast=99.0,
                previous_slow=100.0,
                current_fast=99.0,
                current_slow=100.0,
                high=102.0,
                close=101.0,
                entry_price=100.0,
            ),
            SignalAction.CLOSE,
        )

    def test_fill_relative_take_profit_thresholds_match_source(self) -> None:
        self.assertEqual(
            action(
                position=PositionState.LONG,
                previous_fast=101.0,
                current_fast=101.0,
                close=160.0,
                high=161.0,
                low=159.0,
                entry_price=100.0,
            ),
            SignalAction.CLOSE,
        )
        self.assertEqual(
            action(
                position=PositionState.SHORT,
                close=75.0,
                high=99.0,
                low=74.0,
                entry_price=100.0,
            ),
            SignalAction.CLOSE,
        )

    def test_opposite_reentry_reverses_an_existing_position(self) -> None:
        self.assertEqual(
            action(position=PositionState.LONG, close=99.0, low=98.0, entry_price=100.0),
            SignalAction.SELL,
        )
        self.assertEqual(
            action(
                position=PositionState.SHORT,
                previous_fast=101.0,
                current_fast=102.0,
                current_slow=100.0,
                close=101.0,
                high=102.0,
                entry_price=100.0,
            ),
            SignalAction.BUY,
        )

    def test_defaults_and_indicator_periods_match_source(self) -> None:
        config = make_config()
        strategy = Ema23Ema50Crossover(config)
        self.assertEqual(config.fast_ema_period, 23)
        self.assertEqual(config.slow_ema_period, 50)
        self.assertEqual(config.long_take_profit_multiplier, 1.60)
        self.assertEqual(config.short_take_profit_multiplier, 0.75)
        self.assertEqual(config.warmup_days, 50)
        self.assertEqual(strategy.fast_ema.period, 23)
        self.assertEqual(strategy.slow_ema.period, 50)

    def test_invalid_periods_targets_and_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            Ema23Ema50Crossover(make_config(fast_ema_period=50))
        with self.assertRaisesRegex(ValueError, "long_take_profit_multiplier"):
            Ema23Ema50Crossover(make_config(long_take_profit_multiplier=1.0))
        with self.assertRaisesRegex(ValueError, "short_take_profit_multiplier"):
            Ema23Ema50Crossover(make_config(short_take_profit_multiplier=1.0))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            Ema23Ema50Crossover(make_config(warmup_days=49))

    def test_default_preset_and_marketplace_contract(self) -> None:
        package = Path(__file__).resolve().parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text(encoding="utf-8"))
        marketplace = json.loads((package / "marketplace.json").read_text(encoding="utf-8"))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(preset["strategy"]["instrument_id"], market["instrument_id"])
        self.assertEqual(preset["strategy"]["bar_type"], market["bar_type"])
        self.assertTrue(str(market["bar_type"]).endswith("-1-DAY-LAST-EXTERNAL"))
        self.assertEqual(marketplace["slug"], "ema23-ema50-crossover")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import FunctionType as _FunctionType
from unittest.mock import Mock as _Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema23_ema50_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.Ema23Ema50Crossover
V3_CONFIG = strategy_module.Ema23Ema50CrossoverConfig
SIZING = V3_CLASS._qty
SLUG = "ema23-ema50-crossover"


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
    # At least one live order, and enough that one more order breaches the cap.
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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"fast_ema_period": 45}])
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
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, open_=100.0, low=100.0, high=110.0, close=105.0, volume=1.0):
    return SimpleNamespace(
        bar_type="signal",
        open=SimpleNamespace(as_double=lambda: open_),
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
        volume=SimpleNamespace(as_double=lambda: volume),
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, positions=[], orders=list(open_orders))
    if long or short:
        state.positions.append(
            SimpleNamespace(quantity=1.0, is_long=long, is_short=short, avg_px_open=avg)
        )
    cfg = {**_preset()["strategy"], **config, "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value, multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    for name, value in (attrs or {}).items():
        setattr(stub, name, value)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long = state.short = False
    state.positions = []


def _ema_harness(*, action_state=None, **kwargs):
    attrs = {"_exit_pending": False, "_pending_reversal": None,
             "fast_ema": SimpleNamespace(initialized=True, value=100.0, update_raw=lambda v: None),
             "slow_ema": SimpleNamespace(initialized=True, value=100.0, update_raw=lambda v: None)}
    stub, calls, state = _harness(attrs=attrs, **kwargs)
    return stub, calls, state


def _with_action(action):
    return patch.object(strategy_module, "select_signal_action", return_value=action)


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _ema_harness(short=True, avg=104.0)
    with _with_action(strategy_module.SignalAction.BUY):
        stub.on_bar(_v3_bar(close=105.0))
    assert calls == [("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()
    assert stub._pending_reversal == (OrderSide.BUY, 105.0)
    _flatten(state)
    state.orders = [object()]
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_order_canceled(object())
    getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == OrderSide.BUY


def test_v3_source_stop_close_latches_until_flat():
    stub, calls, state = _ema_harness(long=True)
    with _with_action(strategy_module.SignalAction.CLOSE):
        stub.on_bar(_v3_bar(low=90.0, close=95.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    calls.clear()
    with _with_action(strategy_module.SignalAction.BUY):
        stub.on_bar(_v3_bar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    calls.clear()
    with _with_action(strategy_module.SignalAction.BUY):
        stub.on_bar(_v3_bar())
    assert stub._exit_pending is False and _submitted(calls) == []
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_take_profit_uses_actual_average_fill():
    stub, _, _ = _ema_harness(long=True, avg=123.0)
    with _with_action(None) as chooser:
        stub.on_bar(_v3_bar(low=120.0, high=125.0, close=123.0))
    assert chooser.call_args.kwargs["entry_price"] == 123.0


def test_v3_flat_signal_sizes_one_opening_and_pending_blocks():
    stub, calls, _ = _ema_harness()
    with _with_action(strategy_module.SignalAction.SELL):
        stub.on_bar(_v3_bar(close=105.0))
    getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
    assert [o.order_side for o in _submitted(calls)] == [OrderSide.SELL]
    stub2, calls2, _ = _ema_harness(open_orders=[object()])
    with _with_action(strategy_module.SignalAction.BUY):
        stub2.on_bar(_v3_bar())
    getattr(stub2, SIZING.__name__).assert_not_called()
    assert calls2 == []


def test_v3_legacy_fixed_quantity_mapping_and_shutdown():
    cfg = _preset()["strategy"]
    assert "order_quantity" not in cfg
    assert cfg["order_fraction"] == pytest.approx(1.0 * 61.133 / (cfg["initial_capital"] * cfg["leverage"]))
    stub, calls, _ = _ema_harness(long=True)
    stub._pending_reversal = (OrderSide.SELL, 100.0)
    stub.on_stop()
    assert stub._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()


def test_v3_fill_backstop_latches_alongside_ema_stop():
    stub, calls, state = _ema_harness(short=True, avg=100.0)
    pct = stub.config.stop_loss_pct
    with _with_action(None):
        stub.on_bar(_v3_bar(high=100.0 + pct - 0.01))
    assert calls == []
    with _with_action(strategy_module.SignalAction.SELL) as chooser:
        stub.on_bar(_v3_bar(high=100.0 + pct))
    chooser.assert_not_called()
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(stop_loss_pct=0.05))
