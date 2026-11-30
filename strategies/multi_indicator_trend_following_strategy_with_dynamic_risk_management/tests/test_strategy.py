from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import multi_indicator_trend_following_strategy_with_dynamic_risk_management as strategy_package
from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy import (
    MultiIndicatorTrendFollowingStrategyConfig,
)
from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy import fmz_signal
from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy import risk_levels


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalRulesTest(unittest.TestCase):
    def test_long_signal_requires_every_source_condition(self) -> None:
        values = (101.0, 99.0, 100.0, 101.0, 100.0, 100.0, 55.0, 2.0, 1.0, 95.0, 105.0)
        self.assertEqual(fmz_signal(*values), "LONG")
        self.assertIsNone(fmz_signal(*values[:6], 45.0, *values[7:]))

    def test_short_signal_preserves_direction_and_crossunder(self) -> None:
        values = (99.0, 101.0, 100.0, 99.0, 100.0, 100.0, 45.0, -2.0, -1.0, 95.0, 105.0)
        self.assertEqual(fmz_signal(*values), "SHORT")
        self.assertIsNone(fmz_signal(values[0], 99.0, 100.0, *values[3:]))

    def test_risk_levels_preserve_stop_and_reward_distance(self) -> None:
        self.assertEqual(risk_levels(100.0, "LONG", 2.0, 1.5), (98.0, 103.0))
        self.assertEqual(risk_levels(100.0, "SHORT", 2.0, 1.5), (102.0, 97.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MultiIndicatorTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            ema_fast_length=20,
            ema_slow_length=50,
            rsi_length=14,
            bb_length=20,
            risk_reward_ratio=1.5,
            stop_loss_pct=2.0,
            warmup_days=17,
        )
        self.assertEqual(
            (
                config.ema_fast_length,
                config.ema_slow_length,
                config.rsi_length,
                config.bb_length,
                config.risk_reward_ratio,
                config.stop_loss_pct,
            ),
            (20, 50, 14, 20, 1.5, 2.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MultiIndicatorTrendFollowingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertGreaterEqual(config.warmup_days * 12, 200)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "multi_indicator_trend_following_strategy_with_dynamic_risk_management"
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MultiIndicatorTrendFollowingStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MultiIndicatorTrendFollowingStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MultiIndicatorTrendFollowingStrategy",
                "MultiIndicatorTrendFollowingStrategyConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "multi-indicator-trend-following-strategy-with-dynamic-risk-management",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management import strategy as _module
from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy import MultiIndicatorTrendFollowingStrategy as _Strategy
from strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy import MultiIndicatorTrendFollowingStrategyConfig as _Config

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
    assert event["strategy_slug"] == "multi-indicator-trend-following-strategy-with-dynamic-risk-management"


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
    {'order_fraction': 1.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.9)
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


# --- stop, take-profit, reversal, latch and restart --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

import strategies.multi_indicator_trend_following_strategy_with_dynamic_risk_management.strategy as _mod

_INSTRUMENT = "X.BINANCE"


class _Closes(list):
    """Full Bollinger window whose append is a no-op (indicators are stubbed)."""

    def __init__(self, n):
        super().__init__([100.0] * n)

    def append(self, value):
        pass


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, action=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, entry_price=None,
        fast_ema=_NS(value=1.0, update=lambda v: 1.0), slow_ema=_NS(value=1.0, update=lambda v: 1.0),
        ema_200=_NS(update=lambda v: 1.0), rsi=_NS(update=lambda v: 50.0),
        macd_fast=_NS(update=lambda v: 1.0), macd_slow=_NS(update=lambda v: 1.0),
        macd_signal=_NS(update=lambda v: 1.0), bb_closes=_Closes(cfg.bb_length),
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_process_bar", "_risk_exit_state", "_latch_exit", "_is_flat", "_has_pending_orders",
                 "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=0)


def _run(stub, action, bar=None):
    with _patch.object(_mod, "fmz_signal", return_value=action):
        stub._process_bar(bar or _vbar(), trade=True)


def test_flat_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, "SHORT")
    assert calls == [("enter", _Side.SELL)]


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=98.01))
    assert calls == []
    _run(stub, "LONG", _vbar(low=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, "LONG")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "LONG")
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_and_take_profit():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, None, _vbar(high=102.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, "LONG", _vbar(high=100.5, low=97.0))
    assert calls == [("close", True)] and not stub._exit_pending


def test_signal_in_position_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    _run(stub, "LONG")
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_stop():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, None, _vbar(high=200.5, low=196.01, close=199.0))
    assert calls == []
    _run(stub, None, _vbar(high=200.5, low=196.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, "LONG")
    assert calls == []
