from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy import (
    MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategy,
)
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy import (
    MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig,
)
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy.strategy import PineWma
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy.strategy import SignalEngine


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StubDmi:
    """Return deterministic DMI tuples for focused signal tests."""

    def __init__(self, values: list[tuple[float, float, float]]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float]:
        """Return the next predefined ``(plus_di, minus_di, adx)`` tuple."""
        return next(self.values)


class IndicatorTest(unittest.TestCase):
    def test_wma_uses_larger_weights_for_newer_values(self) -> None:
        average = PineWma(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 14.0 / 6.0)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, values: list[tuple[float, float, float]]) -> SignalEngine:
        engine = SignalEngine(50, 14, 14, 15.0)
        engine.dmi = StubDmi(values)  # type: ignore[assignment]
        return engine

    def test_strong_positive_di_enters_long(self) -> None:
        engine = self._engine([(30.0, 10.0, 15.1)])
        self.assertEqual(engine.update(11.0, 9.0, 10.0), "ENTER_LONG")

    def test_strong_negative_di_closes_long(self) -> None:
        engine = self._engine([(10.0, 30.0, 15.1)])
        self.assertEqual(engine.update(11.0, 9.0, 10.0), "CLOSE_LONG")

    def test_threshold_and_di_equality_are_strict(self) -> None:
        engine = self._engine([(30.0, 10.0, 15.0), (20.0, 20.0, 30.0)])
        self.assertIsNone(engine.update(11.0, 9.0, 10.0))
        self.assertIsNone(engine.update(11.0, 9.0, 10.0))

    def test_wma_does_not_filter_source_entry(self) -> None:
        engine = self._engine([(30.0, 10.0, 20.0)])
        self.assertEqual(engine.update(101.0, 89.0, 90.0), "ENTER_LONG")


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma_length, 50)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.adx_threshold, 15.0)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.warmup_days, 3)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ma_length=strategy_values["ma_length"],
            di_length=strategy_values["di_length"],
            adx_smoothing=strategy_values["adx_smoothing"],
            adx_threshold=strategy_values["adx_threshold"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.ma_length, 2 * config.di_length + config.adx_smoothing))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategy(
                MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-10-MINUTE-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("momentum_average_directional_movement_index_moving_average_crossover_strategy")
        self.assertIs(
            descriptor.strategy_cls,
            MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy import strategy as _module
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy.strategy import MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategy as _Strategy
from strategies.momentum_average_directional_movement_index_moving_average_crossover_strategy.strategy import MomentumAverageDirectionalMovementIndexMovingAverageCrossoverStrategyConfig as _Config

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
    assert event["strategy_slug"] == "momentum-average-directional-movement-index-moving-average-crossover-strategy"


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
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- long-only exits and latch ------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _long_stub(*, long=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False,
    )
    stub._enter = lambda *a: calls.append(("enter", _Side.BUY))
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, signal, bar=None):
    stub.config.bar_type = "BT"
    stub._submit_long_entry = lambda close: stub._enter()
    stub._update_signal = lambda b: {"buy": "ENTER_LONG", "sell": "CLOSE_LONG", None: None}[signal]
    stub.on_bar(bar or _vbar())


def test_flat_buy_signal_enters():
    stub, calls, _ = _long_stub()
    _run(stub, "buy")
    assert calls == [("enter", _Side.BUY)]


def test_long_does_not_add():
    stub, calls, _ = _long_stub(long=True)
    _run(stub, "buy")
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _long_stub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=95.01))
    assert calls == []
    _run(stub, "buy", _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, "buy")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "buy")
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _long_stub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _long_stub(long=True, avg=200.0)
    _run(stub, None, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, None, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _long_stub(pending=True)
    _run(stub, "buy")
    assert calls == []



def test_di_reversal_cancels_and_closes_reduce_only_without_latch():
    stub, calls, _ = _long_stub(long=True)
    _run(stub, "sell")
    assert calls == [("cancel",), ("close", True)] and not stub._exit_pending
