from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triple_ema_crossover_strategy as package
from strategies.triple_ema_crossover_strategy.strategy import SignalDirection
from strategies.triple_ema_crossover_strategy.strategy import TripleEmaCrossoverStrategy
from strategies.triple_ema_crossover_strategy.strategy import TripleEmaCrossoverStrategyConfig
from strategies.triple_ema_crossover_strategy.strategy import WilderAverageTrueRange
from strategies.triple_ema_crossover_strategy.strategy import allocation_quantity
from strategies.triple_ema_crossover_strategy.strategy import crossover_direction
from strategies.triple_ema_crossover_strategy.strategy import protective_prices


class TripleEmaCrossoverStrategyTest(unittest.TestCase):
    def test_crossover_direction_preserves_source_conditions(self) -> None:
        self.assertIs(
            crossover_direction(99.0, 100.0, 101.0, 100.5, 100.0),
            SignalDirection.LONG,
        )
        self.assertIs(
            crossover_direction(101.0, 100.0, 99.0, 99.5, 100.0),
            SignalDirection.SHORT,
        )
        self.assertIsNone(crossover_direction(99.0, 100.0, 101.0, 99.0, 100.0))
        self.assertIsNone(crossover_direction(101.0, 100.0, 99.0, 101.0, 100.0))
        self.assertIsNone(crossover_direction(101.0, 100.0, 102.0, 101.0, 100.0))

    def test_source_defaults_construct_explicit_config(self) -> None:
        config = TripleEmaCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_ema_period=10,
            medium_ema_period=25,
            slow_ema_period=50,
            atr_period=14,
            risk_multiplier=3.0,
            warmup_days=3,
        )
        self.assertEqual(config.fast_ema_period, 10)
        self.assertEqual(config.medium_ema_period, 25)
        self.assertEqual(config.slow_ema_period, 50)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.risk_multiplier, 3.0)

    def test_protective_prices_preserve_three_atr_stop_and_six_atr_target(self) -> None:
        self.assertEqual(
            protective_prices(SignalDirection.LONG, 100.0, 2.0, 3.0),
            (94.0, 112.0),
        )
        self.assertEqual(
            protective_prices(SignalDirection.SHORT, 100.0, 2.0, 3.0),
            (106.0, 88.0),
        )

    def test_allocation_quantity_preserves_ten_percent_of_equity(self) -> None:
        self.assertEqual(allocation_quantity(100000.0, 50000.0, 10.0), 0.2)

    def test_wilder_atr_uses_seed_average_and_recursive_updates(self) -> None:
        atr = WilderAverageTrueRange(3)
        atr.update(11.0, 9.0, 10.0)
        atr.update(13.0, 10.0, 12.0)
        atr.update(15.0, 11.0, 14.0)
        self.assertTrue(atr.initialized)
        self.assertEqual(atr.value, 3.0)
        atr.update(16.0, 14.0, 15.0)
        self.assertEqual(atr.value, 8.0 / 3.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [TripleEmaCrossoverStrategyConfig])
        self.assertEqual(concrete_strategies, [TripleEmaCrossoverStrategy])

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        root = Path(__file__).parents[1]
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        strategy_values = default["strategy"]
        config = TripleEmaCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_ema_period=strategy_values["fast_ema_period"],
            medium_ema_period=strategy_values["medium_ema_period"],
            slow_ema_period=strategy_values["slow_ema_period"],
            atr_period=strategy_values["atr_period"],
            risk_multiplier=strategy_values["risk_multiplier"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = default["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.medium_ema_period)
        self.assertLess(config.medium_ema_period, config.slow_ema_period)
        self.assertTrue(marketplace["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.triple_ema_crossover_strategy import strategy as _module
from strategies.triple_ema_crossover_strategy.strategy import TripleEmaCrossoverStrategy as _Strategy
from strategies.triple_ema_crossover_strategy.strategy import TripleEmaCrossoverStrategyConfig as _Config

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
    assert event["strategy_slug"] == "triple-ema-crossover-strategy"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'fast_ema_period': 30},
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- bracket, reversal, restart and latch behaviour --------------------------------

from types import MethodType as _MethodType


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.triple_ema_crossover_strategy.strategy as strategy_module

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


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, pending=False, direction=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    cfg = _v3_config()
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=_NS(make_price=lambda p: round(p, 4)),
        config=_NS(**{k: getattr(cfg, k) for k in cfg.__struct_fields__}),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: [1] if (live["long"] or live["short"]) else []),
        atr=_NS(value=2.0), _exit_pending=False, _deferred_entry=None, direction=direction,
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _qty=lambda price: 2.0,
        submit_order_list=lambda ol: calls.append(("bracket",) + ol),
        order_factory=_NS(bracket=lambda **kw: (kw["order_side"], kw["quantity"], kw["sl_trigger_price"], kw["tp_price"])),
    )
    stub._update_indicators = lambda bar: stub.direction
    for name in ("_latch_exit", "_is_flat", "_submit_bracket", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


_L, _S = _module.SignalDirection.LONG, _module.SignalDirection.SHORT
_BUY, _SELL = _module.OrderSide.BUY, _module.OrderSide.SELL


def test_flat_signal_submits_sized_bracket():
    stub, calls, _ = _stub(direction=_L)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("bracket", _BUY, 2.0, 94.0, 112.0)]


def test_rejected_sizing_submits_nothing():
    stub, calls, _ = _stub(direction=_S)
    stub._qty = lambda price: None
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_position_without_working_exits_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, pending=True)
    stub.direction = _L
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "bracket"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1][0] == "bracket"


def test_protected_position_ignores_same_side_signal():
    stub, calls, _ = _stub(long=True, pending=True, direction=_L)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, pending=True, direction=_L)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (_L, 100.0)
    closed = _NS(instrument_id=stub.config.instrument_id)
    _Strategy.on_position_closed(stub, closed)  # still short -> no entry
    assert not [c for c in calls if c[0] == "bracket"]
    stub._deferred_entry = (_L, 100.0)
    live["short"] = False
    _Strategy.on_position_closed(stub, closed)  # exits still working -> no entry
    assert not [c for c in calls if c[0] == "bracket"]
    live["pending"] = False
    stub._deferred_entry = (_L, 100.0)
    _Strategy.on_position_closed(stub, closed)
    assert calls[-1] == ("bracket", _BUY, 2.0, 94.0, 112.0)


if __name__ == "__main__":
    unittest.main()
