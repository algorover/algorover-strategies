from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.pivot_momentum_strategy as strategy_package
from strategies.pivot_momentum_strategy.strategy import PivotMomentumStrategy
from strategies.pivot_momentum_strategy.strategy import PivotMomentumStrategyConfig
from strategies.pivot_momentum_strategy.strategy import _EvaluationValues
from strategies.pivot_momentum_strategy.strategy import _HourlyDrivenSignals
from strategies.pivot_momentum_strategy.strategy import _MomentumValues


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class PackageContractTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [PivotMomentumStrategyConfig])
        self.assertEqual(strategies, [PivotMomentumStrategy])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        strategy = preset["strategy"]
        config = PivotMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            smooth_k=strategy["smooth_k"],
            smooth_d=strategy["smooth_d"],
            rsi_length=strategy["rsi_length"],
            stochastic_length=strategy["stochastic_length"],
            roc_length=strategy["roc_length"],
            warmup_days=strategy["warmup_days"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(
            config.warmup_days,
            config.rsi_length + config.stochastic_length + config.smooth_k + config.smooth_d - 2,
        )
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_marketplace_version_is_not_below_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())

        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (2, 0, 0))


class SignalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = PivotMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )

        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.smooth_d, 3)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.roc_length, 9)

    def test_entry_direction_preserves_all_source_conditions(self) -> None:
        long_values = _EvaluationValues(
            close=101.0,
            pivot=100.0,
            momentum=_MomentumValues(60.0, 55.0, 1.0, True, False),
        )
        short_values = _EvaluationValues(
            close=99.0,
            pivot=100.0,
            momentum=_MomentumValues(40.0, 45.0, -1.0, False, True),
        )

        self.assertEqual(PivotMomentumStrategy._entry_side(long_values), OrderSide.BUY)
        self.assertEqual(PivotMomentumStrategy._entry_side(short_values), OrderSide.SELL)
        self.assertIsNone(
            PivotMomentumStrategy._entry_side(
                _EvaluationValues(
                    close=101.0,
                    pivot=100.0,
                    momentum=_MomentumValues(60.0, 55.0, -1.0, True, False),
                )
            )
        )

    def test_daily_evaluation_uses_preceding_hour_for_pivot(self) -> None:
        signals = _HourlyDrivenSignals(1, 1, 2, 2, 1)
        timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)
        daily_offsets = [0.0, 4.0, -3.0, 5.0, -4.0, 6.0, -5.0, 7.0]
        evaluation = None
        for index in range(len(daily_offsets) * 24):
            timestamp += timedelta(hours=1)
            close = 100.0 + daily_offsets[index // 24] + (index % 24) * 0.1
            current = signals.update(timestamp, close + 2.0, close - 2.0, close)
            if current is not None:
                evaluation = current

        self.assertIsNotNone(evaluation)
        assert evaluation is not None
        prior_index = len(daily_offsets) * 24 - 2
        prior_close = (
            100.0
            + daily_offsets[prior_index // 24]
            + (prior_index % 24) * 0.1
        )
        self.assertAlmostEqual(evaluation.pivot, prior_close)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.pivot_momentum_strategy import strategy as _module
from strategies.pivot_momentum_strategy.strategy import PivotMomentumStrategy as _Strategy
from strategies.pivot_momentum_strategy.strategy import PivotMomentumStrategyConfig as _Config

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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "pivot-momentum-strategy"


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
    {'order_fraction': 0.002},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(61.133)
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


# --- exits, latch and reversal (stubbed engine) -------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, **overrides):
    calls = []
    position = _NS(avg_px_open=avg, unrealized_pnl=lambda price: _NS(as_double=lambda: 0.0))
    state = {"long": long, "short": short, "pending": pending,
             "positions": [position] if (long or short) and record else []}
    real = _Strategy(_v3_config(**overrides))
    full = real.config
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(**vars(real))
    stub.__dict__.update(
        id="S-1", config=cfg, signal_bar_type="BT",
        instrument=_NS(multiplier=1.0, price_increment=_NS(as_double=lambda: 0.01)),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        log=_NS(warning=lambda *a: None, error=lambda *a: None, info=lambda *a: None),
    )
    for name, member in vars(_Strategy).items():
        if name.startswith("__"):
            continue
        if isinstance(member, staticmethod):
            setattr(stub, name, getattr(_Strategy, name))
        elif callable(member):
            setattr(stub, name, _MethodType(member, stub))
    stub._enter = lambda *args: calls.append(("enter", args[0])) or True
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10)


def _run(stub, direction, bar=None):
    sides = {1: _Side.BUY, -1: _Side.SELL, 0: None}
    stub._update = lambda bar: object()
    stub._entry_side = lambda values: sides[direction]
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_flat_short_signal_enters_short():
    stub, calls, _ = _stub()
    _run(stub, -1)
    assert calls == [("enter", _Side.SELL)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True)
    _run(stub, 1)
    assert calls == []


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=92.01))
    assert calls == []
    _run(stub, 1, _vbar(low=92.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=108.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=184.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=184.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, 1)
    assert calls == []
