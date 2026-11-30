from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.quadruple_ema_indicators_trading_strategy as package
from strategies.quadruple_ema_indicators_trading_strategy.strategy import QuadrupleEmaIndicatorsTradingStrategy
from strategies.quadruple_ema_indicators_trading_strategy.strategy import QuadrupleEmaIndicatorsTradingStrategyConfig
from strategies.quadruple_ema_indicators_trading_strategy.strategy import SignalDirection
from strategies.quadruple_ema_indicators_trading_strategy.strategy import crossover_direction


class QuadrupleEmaIndicatorsTradingStrategyTest(unittest.TestCase):
    def test_crossover_direction_preserves_source_inequalities(self) -> None:
        self.assertIs(crossover_direction(1.0, 1.0, 2.0, 1.0), SignalDirection.BUY)
        self.assertIs(crossover_direction(2.0, 1.0, 1.0, 2.0), SignalDirection.SELL)
        self.assertIsNone(crossover_direction(2.0, 1.0, 3.0, 2.0))
        self.assertIsNone(crossover_direction(1.0, 2.0, 1.0, 2.0))

    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = QuadrupleEmaIndicatorsTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            ema_slow_period=44,
            ema_fast_period=72,
            dema_period=14,
            warmup_days=12,
        )
        self.assertEqual(config.ema_slow_period, 44)
        self.assertEqual(config.ema_fast_period, 72)
        self.assertEqual(config.dema_period, 14)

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
        self.assertEqual(
            concrete_configs,
            [QuadrupleEmaIndicatorsTradingStrategyConfig],
        )
        self.assertEqual(
            concrete_strategies,
            [QuadrupleEmaIndicatorsTradingStrategy],
        )

    def test_default_config_is_loadable_and_internally_consistent(self) -> None:
        root = Path(__file__).parents[1]
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        strategy = default["strategy"]
        market = default["backtest"]["markets"][0]
        QuadrupleEmaIndicatorsTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            ema_slow_period=strategy["ema_slow_period"],
            ema_fast_period=strategy["ema_fast_period"],
            dema_period=strategy["dema_period"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])
        self.assertTrue(marketplace["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.quadruple_ema_indicators_trading_strategy import strategy as _module
from strategies.quadruple_ema_indicators_trading_strategy.strategy import QuadrupleEmaIndicatorsTradingStrategy as _Strategy
from strategies.quadruple_ema_indicators_trading_strategy.strategy import QuadrupleEmaIndicatorsTradingStrategyConfig as _Config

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
    assert event["strategy_slug"] == "quadruple-ema-indicators-trading-strategy"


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
    {'order_fraction': 0.08},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639246)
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


# --- exits, latch and restart -------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in ('on_bar', '_risk_exit_hit', '_latch_exit', '_is_flat', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


from strategies.quadruple_ema_indicators_trading_strategy.strategy import SignalDirection as _Dir


def _run(stub, direction, bar=None):
    signal = {1: _Dir.BUY, -1: _Dir.SELL}.get(direction)
    stub._update_indicators = lambda close: signal
    b = bar or _vbar()
    b.bar_type = stub.config.bar_type
    stub.on_bar(b)


def test_flat_signal_enters():
    stub, calls, _ = _gstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _gstub(pending=True)
    _run(stub, 1)
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _gstub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=200.5, close=200.0, open_=200.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=200.5, close=200.0, open_=200.0))
    assert calls == [("cancel",), ("close", True)]



def test_opposite_signal_closes_without_opening():
    stub, calls, _ = _gstub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)] and not stub._exit_pending
    stub, calls, _ = _gstub(long=True)
    _run(stub, -1)
    assert calls == [("close", True)]


def test_flat_sell_signal_opens_short_and_same_side_does_not_add():
    stub, calls, _ = _gstub()
    _run(stub, -1)
    assert calls == [("enter", _Side.SELL)]
    stub, calls, _ = _gstub(long=True)
    _run(stub, 1)
    assert calls == []
