from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.onetrend_lite_ema import __all__
from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategy
from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategyConfig
from strategies.onetrend_lite_ema.strategy import PineAtr
from strategies.onetrend_lite_ema.strategy import PineEma
from strategies.onetrend_lite_ema.strategy import SourceAdx
from strategies.onetrend_lite_ema.strategy import trend_zone


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_first_value_seed_and_source_alpha(self) -> None:
        indicator = PineEma(length=3)

        self.assertEqual(indicator.update(10.0), 10.0)
        self.assertEqual(indicator.update(14.0), 12.0)

    def test_atr_seeds_from_true_ranges(self) -> None:
        indicator = PineAtr(length=2)

        self.assertIsNone(indicator.update(10.0, 8.0, 9.0))
        self.assertEqual(indicator.update(13.0, 9.0, 12.0), 3.0)

    def test_adx_warms_both_rma_stages(self) -> None:
        indicator = SourceAdx(length=2)
        values = [
            indicator.update(10.0, 9.0, 9.5),
            indicator.update(11.0, 10.0, 10.5),
            indicator.update(12.0, 11.0, 11.5),
            indicator.update(13.0, 12.0, 12.5),
        ]

        self.assertEqual(values, [None, None, None, 100.0])


class SignalTest(unittest.TestCase):
    def test_source_defaults_choose_strong_multiplier_above_adx_threshold(self) -> None:
        self.assertEqual(trend_zone(103.1, 100.0, 10.0, 21.0, 20.0, 0.3, 0.1), 1)
        self.assertEqual(trend_zone(97.0, 100.0, 10.0, 21.0, 20.0, 0.3, 0.1), 0)

    def test_source_defaults_choose_weak_multiplier_at_adx_threshold(self) -> None:
        self.assertEqual(trend_zone(101.1, 100.0, 10.0, 20.0, 20.0, 0.3, 0.1), 1)
        self.assertEqual(trend_zone(98.9, 100.0, 10.0, 20.0, 20.0, 0.3, 0.1), -1)
        self.assertEqual(trend_zone(101.0, 100.0, 10.0, 20.0, 20.0, 0.3, 0.1), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [OneTrendLiteEmaStrategy, OneTrendLiteEmaStrategyConfig]

        self.assertEqual(__all__, ["OneTrendLiteEmaStrategy", "OneTrendLiteEmaStrategyConfig"])
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("onetrend_lite_ema")

        self.assertIs(resolved.strategy_cls, OneTrendLiteEmaStrategy)
        self.assertIs(resolved.config_cls, OneTrendLiteEmaStrategyConfig)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = OneTrendLiteEmaStrategyConfig(**strategy)

        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        self.assertLess(config.ema_fast_period, config.ema_slow_period)
        self.assertLess(config.atr_multiplier_weak, config.atr_multiplier_strong)
        self.assertGreaterEqual(config.warmup_days * 24, max(config.ema_slow_period, config.atr_period))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.onetrend_lite_ema import strategy as _module
from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategy as _Strategy
from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategyConfig as _Config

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
    assert event["strategy_slug"] == "onetrend-lite-ema"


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
    {'order_fraction': 0.01},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0061133)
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
    stub._submit_long_entry = lambda *a, **k: (calls.append(("enter", _Side.BUY)), True)[1]
    for name in ('_risk_exit_hit', '_latch_exit', '_has_pending', '_has_inflight_orders', 'on_bar'):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _run(stub, direction, bar=None):
    # 1 bull zone, -1 bear zone, 0 neutral.
    stub._process_bar = lambda b: direction
    bar = bar or _vbar(ts=10)
    bar.bar_type = stub.config.bar_type
    stub.on_bar(bar)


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


def test_unexpected_short_is_closed():
    stub, calls, _ = _gstub(short=True)
    _run(stub, 0)
    assert calls[:2] == [("cancel",), ("close", True)] and stub._exit_pending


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



def test_bear_zone_closes_reduce_only_without_latch():
    stub, calls, _ = _gstub(long=True)
    _run(stub, -1)
    assert calls == [("close", True)] and not stub._exit_pending


def test_long_does_not_add():
    stub, calls, _ = _gstub(long=True)
    _run(stub, 1)
    assert calls == []
