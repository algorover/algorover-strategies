from __future__ import annotations

from collections import deque
import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_crossover_bollinger_double_entry as package
from strategies.ema_crossover_bollinger_double_entry.strategy import EmaCrossoverBollingerDoubleEntryStrategy
from strategies.ema_crossover_bollinger_double_entry.strategy import EmaCrossoverBollingerDoubleEntryStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class EmaCrossoverBollingerDoubleEntryStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_crossover_bollinger_double_entry")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_crossover_bollinger_double_entry")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [EmaCrossoverBollingerDoubleEntryStrategyConfig])
        self.assertEqual(concrete_strategies, [EmaCrossoverBollingerDoubleEntryStrategy])

    def test_discovery_and_recommended_preset_contract(self) -> None:
        descriptor = resolve_strategy(
            "ema_crossover_bollinger_double_entry",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(EmaCrossoverBollingerDoubleEntryStrategyConfig, payload["strategy"])
        self.assertIs(descriptor.strategy_cls, EmaCrossoverBollingerDoubleEntryStrategy)
        self.assertIs(descriptor.config_cls, EmaCrossoverBollingerDoubleEntryStrategyConfig)
        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_seeded_ema_and_wilder_atr(self) -> None:
        ema_seed: deque[float] = deque(maxlen=3)
        ema = None
        for value in (1.0, 2.0, 3.0):
            ema = EmaCrossoverBollingerDoubleEntryStrategy._next_ema(value, 3, ema_seed, ema)
        self.assertEqual(ema, 2.0)
        ema = EmaCrossoverBollingerDoubleEntryStrategy._next_ema(4.0, 3, ema_seed, ema)
        self.assertEqual(ema, 3.0)

        atr_seed: deque[float] = deque(maxlen=3)
        atr = None
        for value in (3.0, 6.0, 9.0):
            atr = EmaCrossoverBollingerDoubleEntryStrategy._next_rma(value, 3, atr_seed, atr)
        self.assertEqual(atr, 6.0)
        atr = EmaCrossoverBollingerDoubleEntryStrategy._next_rma(12.0, 3, atr_seed, atr)
        self.assertEqual(atr, 8.0)

    def test_bands_use_population_deviation(self) -> None:
        basis, upper = EmaCrossoverBollingerDoubleEntryStrategy._bands((1.0, 2.0, 3.0), 3, 1.0)
        self.assertEqual(basis, 2.0)
        self.assertAlmostEqual(upper, 2.816496580927726)

    def test_stop_selection_and_risk_sizing(self) -> None:
        self.assertEqual(
            EmaCrossoverBollingerDoubleEntryStrategy._calculate_stop_loss(
                close=100.0,
                atr=4.0,
                lowest_low=91.0,
                use_atr=True,
                atr_multiplier=1.5,
            ),
            94.0,
        )
        self.assertEqual(
            EmaCrossoverBollingerDoubleEntryStrategy._calculate_stop_loss(
                close=100.0,
                atr=4.0,
                lowest_low=91.0,
                use_atr=False,
                atr_multiplier=1.5,
            ),
            91.0,
        )
        self.assertEqual(EmaCrossoverBollingerDoubleEntryStrategy._position_size(1000.0, 3.0, 100.0, 94.0), 5.0)
        with self.assertRaises(ValueError):
            EmaCrossoverBollingerDoubleEntryStrategy._position_size(1000.0, 3.0, 100.0, 100.0)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_bollinger_double_entry import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverBollingerDoubleEntryStrategy
V3_CONFIG = strategy_module.EmaCrossoverBollingerDoubleEntryStrategyConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-bollinger-double-entry"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _leg_stub(**overrides):
    stub = _sizing_stub(**overrides)
    return stub


def _size_leg(stub, *, multiplier, prior_legs=(), gross=0.0, reserved=0.0, equity=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = V3_CLASS._qty(stub, 100.0, multiplier, tuple(prior_legs))
    kwargs = reader.call_args.kwargs
    return result, kwargs


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _leg_stub()
    # Explicit hard cap isolates the boundary from the recommended preset.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg_notional = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    # Second (last allowed) leg with the first leg as a same-bar prior leg: approved.
    qty, kwargs = _size_leg(stub, multiplier=1.0, prior_legs=[("O-1", leg_notional)])
    assert float(qty) == pytest.approx(leg_notional / 200.0, abs=0.01)
    assert kwargs["exclude_order_ids"] == ("O-1",)
    _event(capsys)
    # A third leg on top of two full legs: rejected by the exposure cap.
    qty, _ = _size_leg(stub, multiplier=1.0, prior_legs=[("O-1", leg_notional), ("O-2", leg_notional)])
    assert qty is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_risk_multiplier_is_source_risk_fraction_bounded():
    stub = SimpleNamespace(config=SimpleNamespace(max_size_multiplier=1.0))
    assert V3_CLASS._risk_multiplier(stub, 3.0, 100.0, 94.0) == pytest.approx(0.5)
    assert V3_CLASS._risk_multiplier(stub, 3.0, 100.0, 99.0) == pytest.approx(1.0)
    assert V3_CLASS._risk_multiplier(stub, 3.0, 100.0, 100.0) is None


def _entry_stub(*, legs=0):
    calls = []
    stub = SimpleNamespace(
        instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, max_size_multiplier=1.0),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(client_order_id=f"O-{len(calls) + 1}", **kw)),
        submit_order=lambda order: calls.append(order),
        log=SimpleNamespace(warning=lambda msg: None),
        _legs=legs,
        _qty=lambda price, multiplier, prior: 2.0,
    )
    stub._risk_multiplier = MethodType(V3_CLASS._risk_multiplier, stub)
    return stub, calls


def test_same_bar_legs_record_prior_notional_for_the_next_leg():
    stub, calls = _entry_stub()
    prior = []
    assert V3_CLASS._submit_risk_entry(stub, 3.0, 100.0, 94.0, prior)
    assert prior == [("O-1", 200.0)] and stub._legs == 1
    assert calls[0].order_side == OrderSide.BUY


def _bar_stub(*, long=False, recorded=True, stop=None, pending=False, in_position_flag=False):
    calls = []
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="BAR"),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: [object()] if (long and recorded) else []),
        _update_values=lambda **kw: (None, None),
        _ready=lambda *a: False,
        _stop_loss=stop, _in_position=in_position_flag, _legs=1, _exit_pending=False,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _fast_ema=None, _slow_ema=None, _previous_close=None, _previous_upper=None,
    )
    for name in ("_has_position", "_strategy_position_recorded", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls


def _bar():
    v = SimpleNamespace(as_double=lambda: 100.0)
    return SimpleNamespace(bar_type="BAR", high=v, low=v, close=v)


def test_restart_position_without_recorded_stop_is_closed_through_latch():
    stub, calls = _bar_stub(long=True, stop=None)
    V3_CLASS.on_bar(stub, _bar())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_position is False


def test_unrecorded_position_is_closed_and_recorded_protected_position_is_kept():
    stub, calls = _bar_stub(long=True, recorded=False, stop=90.0, in_position_flag=True)
    V3_CLASS.on_bar(stub, _bar())
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2 = _bar_stub(long=True, stop=90.0, in_position_flag=True)
    V3_CLASS.on_bar(stub2, _bar())
    assert calls2 == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True)
    stub._exit_pending = True
    V3_CLASS.on_bar(stub, _bar())
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    V3_CLASS.on_bar(stub, _bar())
    assert stub._exit_pending is False and stub._legs == 0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.6},
    {"max_size_multiplier": 1.5},
    {"max_total_exposure_fraction": 1.5},
    {"risk_per_trade": 100.0},
    {"atr_multiplier": 0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
