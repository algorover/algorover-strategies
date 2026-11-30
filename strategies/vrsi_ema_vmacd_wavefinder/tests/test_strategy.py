from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import vrsi_ema_vmacd_wavefinder as strategy_package
from strategies.vrsi_ema_vmacd_wavefinder.strategy import VrsiEmaVmacdWavefinderConfig
from strategies.vrsi_ema_vmacd_wavefinder.strategy import entry_signal
from strategies.vrsi_ema_vmacd_wavefinder.strategy import exit_signal


class SignalRulesTest(unittest.TestCase):
    def test_first_entry_branch_preserves_stochastic_and_vmacd_rise(self) -> None:
        self.assertTrue(
            entry_signal(
                lcount=2,
                k_values=(40.0, 44.0),
                d=43.0,
                dm_values=(0.1, 0.2),
                low_ema=100.0,
                close_sma=100.0,
                sma_values=(100.0,),
            ),
        )
        self.assertFalse(
            entry_signal(
                lcount=1,
                k_values=(40.0, 44.0),
                d=43.0,
                dm_values=(0.1, 0.2),
                low_ema=100.0,
                close_sma=100.0,
                sma_values=(100.0,),
            ),
        )

    def test_second_and_third_entry_branches_are_independent(self) -> None:
        self.assertTrue(
            entry_signal(
                lcount=0,
                k_values=(50.0, 47.0, 53.0),
                d=60.0,
                dm_values=(0.3,),
                low_ema=100.0,
                close_sma=100.0,
                sma_values=(100.0,),
            ),
        )
        self.assertTrue(
            entry_signal(
                lcount=0,
                k_values=(10.0,),
                d=20.0,
                dm_values=(0.1, 0.2, 0.3),
                low_ema=106.0,
                close_sma=100.0,
                sma_values=(97.0, 98.0, 99.0, 100.0),
            ),
        )

    def test_exit_preserves_exact_confirm_count_and_sma_threshold(self) -> None:
        self.assertTrue(exit_signal(100.0, 100.0, 2, 2))
        self.assertFalse(exit_signal(100.0, 100.0, 3, 2))
        self.assertTrue(exit_signal(98.9, 100.0, 0, 2))
        self.assertFalse(exit_signal(99.0, 100.0, 0, 2))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = VrsiEmaVmacdWavefinderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=20,
            confirm_bars=2,
            short_period=12,
            long_period=26,
            smoothing_period=9,
            length_rsi=14,
            length_stoch=14,
            smooth_k=3,
            smooth_d=3,
            oversold=25.0,
            overbought=75.0,
            warmup_days=45,
        )
        self.assertEqual(
            (
                config.length,
                config.confirm_bars,
                config.short_period,
                config.long_period,
                config.smoothing_period,
                config.length_rsi,
                config.length_stoch,
                config.smooth_k,
                config.smooth_d,
                config.oversold,
                config.overbought,
            ),
            (20, 2, 12, 26, 9, 14, 14, 3, 3, 25.0, 75.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = VrsiEmaVmacdWavefinderConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 37)
        self.assertGreater(config.order_fraction, 0.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "vrsi_ema_vmacd_wavefinder",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "VrsiEmaVmacdWavefinder")
        self.assertEqual(descriptor.config_cls.__name__, "VrsiEmaVmacdWavefinderConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["VrsiEmaVmacdWavefinder", "VrsiEmaVmacdWavefinderConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "vrsi-ema-vmacd-wavefinder")
        self.assertTrue(payload["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vrsi_ema_vmacd_wavefinder import strategy as _module
from strategies.vrsi_ema_vmacd_wavefinder.strategy import VrsiEmaVmacdWavefinder as _Strategy
from strategies.vrsi_ema_vmacd_wavefinder.strategy import VrsiEmaVmacdWavefinderConfig as _Config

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
    assert event["strategy_slug"] == "vrsi-ema-vmacd-wavefinder"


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
    {"order_fraction": 0.05, "max_total_exposure_fraction": 0.04},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, restart, reversal and latch behaviour ------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], **extra}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *a: calls.append(("enter", side)),
        unsubscribe_bars=lambda bt: calls.append(("unsubscribe",)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert ("cancel",) in calls and ("close", True) in calls


def test_latch_keeps_closing_until_flat_and_idle():
    stub, calls, live = _stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending
    live["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and not stub._exit_pending


def test_percent_stop_boundaries_from_actual_fill():
    long_stub, _, _ = _stub(long=True, avg=200.0)
    assert not long_stub._stop_hit(201.0, 200.0 - 2 * _PCT + 0.01, is_long=True)
    assert long_stub._stop_hit(201.0, 200.0 - 2 * _PCT, is_long=True)
    short_stub, _, _ = _stub(short=True, avg=200.0)
    assert not short_stub._stop_hit(200.0 + 2 * _PCT - 0.01, 199.0, is_long=False)
    assert short_stub._stop_hit(200.0 + 2 * _PCT, 199.0, is_long=False)


def test_restart_position_without_record_is_stopped():
    stub, _, _ = _stub(long=True, record=False)
    assert stub._stop_hit(101.0, 99.0, is_long=True)


from collections import deque as _deque


def _run(stub, live, bar=None, enter=False, leave=False, warm=True):
    value = (lambda v: 90.0) if warm else (lambda v: None)
    stub.low_ema = _NS(update=value)
    stub.close_ema = _NS(update=lambda v: 90.0)
    stub.close_sma = _NS(update=lambda v: 95.0)
    stub.close_stoch = _NS(update=lambda v: (50.0, 40.0))
    stub.low_stoch = _NS(update=lambda v: (50.0, 40.0))
    stub.vmacd = _NS(update=lambda c, v: 1.0)
    stub.bcount = stub.lcount = 0
    stub.k_values, stub.dm_values, stub.sma_values = _deque(maxlen=3), _deque(maxlen=3), _deque(maxlen=4)
    stub._process_bar = _MethodType(_Strategy._process_bar, stub)
    with _patch.object(_module, "entry_signal", return_value=enter), \
            _patch.object(_module, "exit_signal", return_value=leave):
        _Strategy.on_bar(stub, bar or _mbar())


def test_flat_entry_signal_enters_long():
    stub, calls, live = _stub()
    _run(stub, live, enter=True)
    assert len(_entries(calls)) == 1


def test_stop_latches_reduce_only_and_blocks_entries():
    stub, calls, live = _stub(long=True)
    _run(stub, live, _mbar(low=100.0 - _PCT), enter=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, live, enter=True)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub, live, enter=True)
    assert not stub._exit_pending and len(_entries(calls)) == 1


def test_stop_checked_before_indicator_warmup():
    stub, calls, live = _stub(long=True)
    _run(stub, live, _mbar(low=100.0 - _PCT), warm=False)
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_record_closes():
    stub, calls, live = _stub(long=True, record=False)
    _run(stub, live)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_signal_exit_is_reduce_only():
    stub, calls, live = _stub(long=True)
    _run(stub, live, leave=True, enter=True)
    assert calls == [("close", True)] and not stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, live = _stub(pending=True)
    _run(stub, live, enter=True)
    assert not _entries(calls)


if __name__ == "__main__":
    unittest.main()
