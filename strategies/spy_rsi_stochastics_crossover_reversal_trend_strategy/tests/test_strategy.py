from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.spy_rsi_stochastics_crossover_reversal_trend_strategy.strategy import (
    SpyRsiStochasticsCrossoverReversalTrendStrategyConfig,
)
from strategies.spy_rsi_stochastics_crossover_reversal_trend_strategy.strategy import (
    evaluate_rsi_crossovers,
)


class RsiCrossoverDecisionTest(unittest.TestCase):
    def test_long_requires_both_upward_crosses_outside_deadzone(self) -> None:
        decision = evaluate_rsi_crossovers(
            previous_fast=58.0,
            previous_slow=60.0,
            previous_sma=59.0,
            fast=64.0,
            slow=61.0,
            sma=62.0,
            upper_threshold=83.0,
            lower_threshold=25.0,
            upper_deadzone=61.0,
            lower_deadzone=39.0,
        )
        self.assertTrue(decision.enter_long)
        self.assertTrue(decision.exit_short)
        self.assertFalse(decision.enter_short)

    def test_short_requires_both_downward_crosses_outside_deadzone(self) -> None:
        decision = evaluate_rsi_crossovers(
            previous_fast=42.0,
            previous_slow=40.0,
            previous_sma=41.0,
            fast=35.0,
            slow=38.0,
            sma=37.0,
            upper_threshold=83.0,
            lower_threshold=25.0,
            upper_deadzone=61.0,
            lower_deadzone=39.0,
        )
        self.assertTrue(decision.enter_short)
        self.assertTrue(decision.exit_long)
        self.assertFalse(decision.enter_long)

    def test_deadzone_blocks_entry_but_threshold_still_exits(self) -> None:
        deadzone = evaluate_rsi_crossovers(
            previous_fast=48.0,
            previous_slow=50.0,
            previous_sma=49.0,
            fast=55.0,
            slow=52.0,
            sma=53.0,
            upper_threshold=83.0,
            lower_threshold=25.0,
            upper_deadzone=61.0,
            lower_deadzone=39.0,
        )
        self.assertFalse(deadzone.enter_long)
        overbought = evaluate_rsi_crossovers(
            previous_fast=82.0,
            previous_slow=80.0,
            previous_sma=81.0,
            fast=84.0,
            slow=80.0,
            sma=82.0,
            upper_threshold=83.0,
            lower_threshold=25.0,
            upper_deadzone=61.0,
            lower_deadzone=39.0,
        )
        self.assertTrue(overbought.exit_long)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = SpyRsiStochasticsCrossoverReversalTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            slow_rsi_length=64,
            fast_rsi_length=9,
            rsi_sma_length=3,
            upper_threshold=83.0,
            lower_threshold=25.0,
            upper_deadzone=61.0,
            lower_deadzone=39.0,
            max_entries=3,
        )
        self.assertEqual(config.slow_rsi_length, 64)
        self.assertEqual(config.fast_rsi_length, 9)
        self.assertEqual(config.rsi_sma_length, 3)
        self.assertEqual(config.max_entries, 3)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = SpyRsiStochasticsCrossoverReversalTrendStrategyConfig(
            **payload["strategy"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.upper_threshold, config.lower_threshold)
        self.assertGreater(config.upper_deadzone, config.lower_deadzone)
        self.assertGreaterEqual(config.warmup_days * 12, config.slow_rsi_length + 1)

    def test_local_discovery_resolves_public_classes(self) -> None:
        descriptor = resolve_strategy(
            "spy_rsi_stochastics_crossover_reversal_trend_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.config_cls,
            SpyRsiStochasticsCrossoverReversalTrendStrategyConfig,
        )
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "SpyRsiStochasticsCrossoverReversalTrendStrategy",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

PACKAGE = Path(__file__).resolve().parents[1]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(STRATEGY_CLASS, SIZING_METHOD)(stub, 100.0, **kwargs)
    assert reader.call_count == 1
    assert reader.call_args.args == (stub.portfolio, stub.cache, [stub.config.instrument_id])
    assert reader.call_args.kwargs["fallback_price"] == 100.0
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLASS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.spy_rsi_stochastics_crossover_reversal_trend_strategy import (  # noqa: E402
    SpyRsiStochasticsCrossoverReversalTrendStrategy,
)
from strategies.spy_rsi_stochastics_crossover_reversal_trend_strategy import (  # noqa: E402
    strategy as strategy_module,
)
from strategies.spy_rsi_stochastics_crossover_reversal_trend_strategy.strategy import (  # noqa: E402
    RsiDecision,
)

STRATEGY_CLASS = SpyRsiStochasticsCrossoverReversalTrendStrategy
CONFIG_CLASS = SpyRsiStochasticsCrossoverReversalTrendStrategyConfig
SIZING_METHOD = "_qty"
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
S = SpyRsiStochasticsCrossoverReversalTrendStrategy


def test_last_allowed_pyramid_leg_succeeds_and_next_is_rejected(capsys):
    cfg = _preset()["strategy"]
    leg = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert _size(_sizing_stub(max_equivalent_leverage=cfg["leverage"] * cfg["max_total_exposure_fraction"]), gross=leg * (cfg["max_entries"] - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(_sizing_stub(max_equivalent_leverage=cfg["leverage"] * cfg["max_total_exposure_fraction"]), gross=leg * cfg["max_entries"]) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, long=False, short=False, pending=False, decision=RsiDecision(),
              avg_px_open=100.0, open_positions=None, entry_count=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), entry_count=entry_count, pending_reversal=None,
        _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, max_entries=3),
        signal=SimpleNamespace(update=lambda close: decision),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_close_position"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_same_side_add_until_source_pyramid_ceiling():
    stub, calls, _ = _bar_stub(long=True, decision=RsiDecision(enter_long=True), entry_count=2)
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(long=True, decision=RsiDecision(enter_long=True), entry_count=3)
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == []


def test_submit_entry_respects_ceiling_and_sizing_rejection():
    submitted = []
    stub = SimpleNamespace(entry_count=3, config=SimpleNamespace(max_entries=3, instrument_id=INSTRUMENT),
                           _has_pending_orders=lambda: False, _qty=lambda price: 1.0,
                           order_factory=SimpleNamespace(market=lambda **kw: kw),
                           submit_order=submitted.append)
    S._submit_entry(stub, OrderSide.BUY, 100.0)
    stub.entry_count = 2
    stub._qty = lambda price: None
    S._submit_entry(stub, OrderSide.BUY, 100.0)
    assert submitted == [] and stub.entry_count == 2
    stub._qty = lambda price: 1.0
    S._submit_entry(stub, OrderSide.BUY, 100.0)
    assert len(submitted) == 1 and stub.entry_count == 3


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, _ = _bar_stub(long=True, decision=RsiDecision(enter_short=True, exit_long=True))
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)] and stub.pending_reversal == OrderSide.SELL
    flat, flat_calls, _ = _bar_stub(pending=True)
    flat.pending_reversal = OrderSide.SELL
    S._process_bar(flat, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert flat_calls == []
    flat._has_pending_orders = lambda: False
    S._process_bar(flat, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert flat_calls == [("enter", OrderSide.SELL, 100.0)]


def test_stop_loss_latches_reduce_only_close_and_clears_reversal():
    stub, calls, _ = _bar_stub(long=True, decision=RsiDecision(enter_long=True), avg_px_open=100.0)
    stub.pending_reversal = OrderSide.SELL
    S._process_bar(stub, _market_bar(101.0, 90.0, 95.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.pending_reversal is None


def test_short_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    S._process_bar(stub, _market_bar(109.99, 99.0, 105.0), allow_orders=True)
    assert calls == []
    S._process_bar(stub, _market_bar(110.0, 99.0, 105.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_by_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, decision=RsiDecision(enter_long=True))
    stub._exit_pending = True
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    S._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.03},
    {"max_entries": 4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))
