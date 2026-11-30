from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.sma_atr_dynamic_risk_reward_trend_following import __all__
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import RollingSma
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SignalSnapshot
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SmaAtrDynamicRiskRewardTrendFollowingConfig
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SmaAtrSignal
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import WilderAtr
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import exit_touched


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class IndicatorTest(unittest.TestCase):
    def test_sma_uses_exact_rolling_window(self) -> None:
        indicator = RollingSma(3)
        indicator.update(1.0)
        indicator.update(2.0)
        self.assertIsNone(indicator.value)
        indicator.update(3.0)
        self.assertEqual(indicator.value, 2.0)
        indicator.update(6.0)
        self.assertEqual(indicator.value, 11.0 / 3.0)

    def test_atr_seeds_with_simple_average_then_uses_wilder_update(self) -> None:
        indicator = WilderAtr(3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertIsNone(indicator.value)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)


class SourceBehaviorTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = SmaAtrDynamicRiskRewardTrendFollowingConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            sma_short_period=7,
            sma_medium_period=25,
            sma_long_period=99,
            atr_length=14,
            atr_multiplier=1.0,
            warmup_days=5,
            trade_start_ns=1779148800000000000,
        )
        self.assertEqual(config.sma_short_period, 7)
        self.assertEqual(config.sma_medium_period, 25)
        self.assertEqual(config.sma_long_period, 99)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 1.0)

    def test_crossover_enters_long_and_uses_six_to_one_reward(self) -> None:
        signal = SmaAtrSignal(
            short_period=2,
            medium_period=3,
            long_period=4,
            atr_length=2,
            atr_multiplier=1.0,
        )
        snapshots = []
        for close in [6.0, 5.0, 4.0, 3.0, 8.0]:
            snapshots.append(signal.update(high=close + 1.0, low=close - 1.0, close=close))
        snapshot = snapshots[-1]
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(snapshot.entry_side, 1)
        self.assertEqual(snapshot.risk_reward_ratio, 6.0)

    def test_non_cross_bar_returns_default_two_to_one_reward(self) -> None:
        signal = SmaAtrSignal(
            short_period=2,
            medium_period=3,
            long_period=4,
            atr_length=2,
            atr_multiplier=1.0,
        )
        snapshot = None
        for close in [1.0, 2.0, 3.0, 4.0, 5.0]:
            snapshot = signal.update(high=close + 1.0, low=close - 1.0, close=close)
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(snapshot.entry_side, 0)
        self.assertEqual(snapshot.risk_reward_ratio, 2.0)

    def test_prior_stop_or_target_touch_exits_position(self) -> None:
        snapshot = SignalSnapshot(
            entry_side=0,
            risk_reward_ratio=2.0,
            long_stop=95.0,
            long_target=110.0,
            short_stop=105.0,
            short_target=90.0,
        )
        self.assertTrue(
            exit_touched(side=1, bar_open=100.0, high=111.0, low=99.0, snapshot=snapshot),
        )
        self.assertTrue(
            exit_touched(side=-1, bar_open=100.0, high=101.0, low=89.0, snapshot=snapshot),
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "SmaAtrDynamicRiskRewardTrendFollowingConfig",
                "SmaAtrDynamicRiskRewardTrendFollowingStrategy",
            ],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("sma_atr_dynamic_risk_reward_trend_following")
        self.assertEqual(
            resolved.strategy_cls.__name__,
            "SmaAtrDynamicRiskRewardTrendFollowingStrategy",
        )
        self.assertEqual(
            resolved.config_cls.__name__,
            "SmaAtrDynamicRiskRewardTrendFollowingConfig",
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["sma_short_period"], strategy["sma_medium_period"])
        self.assertLess(strategy["sma_medium_period"], strategy["sma_long_period"])
        self.assertGreaterEqual(strategy["warmup_days"] * 24, strategy["sma_long_period"])
        SmaAtrDynamicRiskRewardTrendFollowingConfig(**strategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_atr_dynamic_risk_reward_trend_following import strategy as _module
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SmaAtrDynamicRiskRewardTrendFollowingStrategy as _Strategy
from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SmaAtrDynamicRiskRewardTrendFollowingConfig as _Config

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
    assert event["strategy_slug"] == "sma-atr-dynamic-risk-reward-trend-following"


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
    {'leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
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


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from strategies.sma_atr_dynamic_risk_reward_trend_following.strategy import SignalSnapshot as _Snap


def _snap(side=0):
    return _Snap(entry_side=side, risk_reward_ratio=2.0, long_stop=90.0, long_target=120.0,
                 short_stop=110.0, short_target=80.0)


def _s(side=0, active=None, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_current_side"), **kw)
    stub.signal = _NS(update=lambda **k: stub.next)
    stub.next = _snap(side)
    stub._active_exit = active
    return stub, calls, live


def _run(stub, bar=None):
    _Strategy._process_bar(stub, bar or _mbar(), allow_orders=True)


def test_flat_signal_enters():
    stub, calls, _ = _s(side=1)
    _run(stub)
    assert calls == [("enter", _Side.BUY)] and stub._active_exit == stub.next


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(side=1, long=True)
    _run(stub)
    assert calls == []


def test_warmup_bars_never_trade():
    stub, calls, _ = _s(side=1)
    _Strategy._process_bar(stub, _mbar(), allow_orders=False)
    assert calls == [] and stub._active_exit == stub.next


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True, avg=100.0)
    _run(stub, _mbar(high=100.5, low=95.01))
    assert calls == []
    _run(stub, _mbar(high=100.5, low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.next = _snap(1)
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss_at_boundary():
    stub, calls, _ = _s(short=True, avg=100.0)
    _run(stub, _mbar(high=104.99, low=99.5))
    assert calls == []
    _run(stub, _mbar(high=105.0, low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _run(stub, _mbar(high=200.5, low=190.01, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=200.5, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_source_dynamic_exit_closes_reduce_only_without_entry():
    stub, calls, _ = _s(side=-1, long=True, active=_snap())
    _run(stub, _mbar(high=121.0, low=99.5))
    assert calls == [("close", True)] and stub._active_exit is None and not _entries(calls)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(side=1, short=True)
    _run(stub)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(side=-1, pending=True)
    _run(stub)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
