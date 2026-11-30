from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_sma_stochastic_breakeven.strategy import DualSmaStochasticBreakeven
from strategies.dual_sma_stochastic_breakeven.strategy import DualSmaStochasticBreakevenConfig
from strategies.dual_sma_stochastic_breakeven import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DualSmaStochasticBreakeven
CONFIG_CLS = DualSmaStochasticBreakevenConfig
SIZE_METHOD = "_qty"
SLUG = "dual-sma-stochastic-breakeven"
LEGACY_NOTIONAL = 0.1
STOP_PARAM = "stop_loss_percent"
INVALID = [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
    {"fast_sma_period": 300},
]


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DualSmaStochasticBreakevenConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = DualSmaStochasticBreakeven(self.config)

    def test_source_defaults_from_explicit_config(self) -> None:
        self.assertEqual(self.config.fast_sma_period, 34)
        self.assertEqual(self.config.slow_sma_period, 200)
        self.assertEqual(self.config.stochastic_k_period, 9)
        self.assertEqual(self.config.stochastic_d_period, 3)
        self.assertEqual(self.config.stochastic_smooth_k, 3)
        self.assertEqual(self.config.stop_loss_percent, 2.0)
        self.assertEqual(self.config.take_profit_percent, 4.0)
        self.assertEqual(self.config.breakeven_trigger_percent, 2.0)
        self.assertEqual(self.config.order_fraction, 0.1)

    def test_signal_direction_preserves_long_and_short_rules(self) -> None:
        long_direction = self.strategy._signal_direction(
            previous_close=99.0,
            previous_fast_sma=100.0,
            close=102.0,
            fast_sma=101.0,
            slow_sma=98.0,
            stochastic_k=21.0,
            long_stochastic_floor=20.0,
            short_stochastic_ceiling=80.0,
        )
        short_direction = self.strategy._signal_direction(
            previous_close=101.0,
            previous_fast_sma=100.0,
            close=98.0,
            fast_sma=99.0,
            slow_sma=102.0,
            stochastic_k=79.0,
            long_stochastic_floor=20.0,
            short_stochastic_ceiling=80.0,
        )
        self.assertEqual(long_direction, 1)
        self.assertEqual(short_direction, -1)

    def test_signal_requires_price_cross_trend_and_stochastic_filter(self) -> None:
        direction = self.strategy._signal_direction(
            previous_close=101.0,
            previous_fast_sma=100.0,
            close=102.0,
            fast_sma=101.0,
            slow_sma=98.0,
            stochastic_k=10.0,
            long_stochastic_floor=20.0,
            short_stochastic_ceiling=80.0,
        )
        self.assertEqual(direction, 0)

    def test_long_exit_lifecycle_arms_then_uses_breakeven(self) -> None:
        exit_reason, arm = self.strategy._exit_decision(
            side=1,
            entry_price=100.0,
            high=103.0,
            low=99.0,
            close=102.0,
            breakeven_armed=False,
        )
        self.assertIsNone(exit_reason)
        self.assertTrue(arm)
        exit_reason, _ = self.strategy._exit_decision(
            side=1,
            entry_price=100.0,
            high=101.0,
            low=99.9,
            close=100.5,
            breakeven_armed=True,
        )
        self.assertEqual(exit_reason, "stop")

    def test_short_fixed_stop_and_take_profit(self) -> None:
        stopped, _ = self.strategy._exit_decision(
            side=-1,
            entry_price=100.0,
            high=102.1,
            low=99.0,
            close=101.0,
            breakeven_armed=False,
        )
        targeted, _ = self.strategy._exit_decision(
            side=-1,
            entry_price=100.0,
            high=101.0,
            low=95.9,
            close=97.0,
            breakeven_armed=False,
        )
        self.assertEqual(stopped, "stop")
        self.assertEqual(targeted, "take_profit")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualSmaStochasticBreakevenConfig(**values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_sma_period, config.slow_sma_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_sma_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_sma_stochastic_breakeven",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualSmaStochasticBreakevenConfig)
        self.assertIs(descriptor.strategy_cls, DualSmaStochasticBreakeven)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _process_stub(*, side=0, entry=100.0, net=None, pending=False):
    real = Strategy(_config())
    calls = []
    state = {"side": side, "net": side if net is None else net, "pending": pending}
    stub = SimpleNamespace(
        config=real.config, _closes=real._closes, _highs=real._highs, _lows=real._lows,
        _raw_stochastic=real._raw_stochastic, _stochastic_k_values=real._stochastic_k_values,
        _breakeven_side=0, _pending_entry_direction=0, _exit_pending=False,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["net"] > 0,
                                  is_net_short=lambda i: state["net"] < 0),
        _position_state=lambda: (state["side"], entry if state["side"] else None),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda direction, price: calls.append(("enter", direction, price)),
    )
    for name in ("_sma", "_update_stochastic", "_exit_decision", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    stub._signal_direction = Strategy._signal_direction
    return stub, calls, state


def test_stop_exit_cancels_closes_reduce_only_and_latches():
    stub, calls, state = _process_stub(side=1, entry=100.0)
    stub._pending_entry_direction = -1
    Strategy._process_bar(stub, _market_bar(100.5, 98.0, 98.5), True)
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._pending_entry_direction == 0
    state["side"] = state["net"] = 0
    state["pending"] = True
    Strategy._process_bar(stub, _market_bar(99.0, 98.0, 98.5), True)
    assert stub._exit_pending is True
    state["pending"] = False
    Strategy._process_bar(stub, _market_bar(99.0, 98.0, 98.5), True)
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _process_stub(side=0, net=1)
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), True)
    assert calls == [("cancel",), ("close", True)]


def test_pending_reversal_enters_only_when_flat_without_pending_orders():
    stub, calls, state = _process_stub(side=0, pending=True)
    stub._pending_entry_direction = 1
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), True)
    assert calls == []
    state["pending"] = False
    Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), True)
    assert calls == [("enter", 1, 100.0)]
