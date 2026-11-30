from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.rsi_strategy_backtesting_and_optimization.strategy import RsiBacktestingOptimizationConfig
from strategies.rsi_strategy_backtesting_and_optimization.strategy import bracket_levels
from strategies.rsi_strategy_backtesting_and_optimization.strategy import entry_direction
from strategies.rsi_strategy_backtesting_and_optimization.strategy import exit_reason


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class SourceSemanticsTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiBacktestingOptimizationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.order_fraction, 0.05)
        self.assertEqual(config.leverage, 10.0)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_trigger, 20.0)
        self.assertEqual(config.stop_rsi_top, 70.0)
        self.assertEqual(config.stop_rsi_bottom, 30.0)
        self.assertEqual(config.stop_loss_fraction, 0.03)
        self.assertEqual(config.take_profit_fraction, 0.01)
        self.assertEqual(config.cooldown_bars, 24)

    def test_entries_use_inclusive_extreme_levels(self) -> None:
        self.assertEqual(entry_direction(20.0, 20.0, False), 1)
        self.assertEqual(entry_direction(80.0, 20.0, False), -1)
        self.assertEqual(entry_direction(50.0, 20.0, False), 0)
        self.assertEqual(entry_direction(20.0, 20.0, True), 0)

    def test_brackets_preserve_source_reference_price(self) -> None:
        self.assertEqual(bracket_levels(100.0, 0.03, 0.01), (97.0, 101.0, 103.0, 99.0))

    def test_long_and_short_exit_paths(self) -> None:
        common = {
            "rsi": 50.0,
            "high": 100.0,
            "low": 96.0,
            "close": 99.0,
            "entry_reference": 100.0,
            "stop_rsi_top": 70.0,
            "stop_rsi_bottom": 30.0,
            "stop_loss_fraction": 0.03,
            "take_profit_fraction": 0.01,
        }
        self.assertEqual(exit_reason(position_direction=1, **common), "stop_loss")
        self.assertEqual(
            exit_reason(position_direction=-1, **{**common, "high": 104.0, "low": 100.0}),
            "stop_loss",
        )
        self.assertEqual(
            exit_reason(position_direction=1, **{**common, "rsi": 70.0, "low": 99.0}),
            "rsi_top",
        )
        self.assertEqual(
            exit_reason(
                position_direction=-1,
                **{**common, "rsi": 30.0, "low": 99.5, "close": 100.0},
            ),
            "rsi_bottom",
        )


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        config = RsiBacktestingOptimizationConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.stop_rsi_bottom, config.stop_rsi_top)
        self.assertLess(config.rsi_trigger, 50.0)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.rsi_period * 3)

    def test_local_discovery_resolves_package(self) -> None:
        self.assertIsNotNone(resolve_strategy("rsi_strategy_backtesting_and_optimization"))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = __import__(
            "strategies.rsi_strategy_backtesting_and_optimization",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            ["RsiBacktestingOptimizationConfig", "RsiBacktestingOptimizationStrategy"],
        )

    def test_python_sources_are_english_only(self) -> None:
        for source_path in PACKAGE_DIR.rglob("*.py"):
            source = source_path.read_text()
            self.assertNotRegex(source, r"[\u3400-\u9fff]", source_path.name)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_strategy_backtesting_and_optimization import strategy as _module
from strategies.rsi_strategy_backtesting_and_optimization.strategy import RsiBacktestingOptimizationStrategy as _Strategy
from strategies.rsi_strategy_backtesting_and_optimization.strategy import RsiBacktestingOptimizationConfig as _Config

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
    assert event["strategy_slug"] == "rsi-strategy-backtesting-and-optimization"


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
    {'order_fraction': 0.07},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_fraction': 1e-05},
    {'stop_loss_fraction': 1.0},
    {'take_profit_fraction': 1e-05},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_fraction"]["constraints"]["minimum"] > 0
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
    cfg.bar_type = "BT"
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


_LONG, _SHORT, _NONE = 0.1, 0.9, 0.5


def _s(rsi=_NONE, **kw):
    stub, calls, live = _stub(methods=("_process_bar", "_position_direction"), **kw)
    stub._latest_close = 0.0
    stub._cooldown_remaining = 0
    stub._pending_reversal = 0
    stub.rsi = _NS(update_raw=lambda close: None, initialized=True, value=rsi)
    stub._submit_entry = lambda direction, close: stub._enter(
        _Side.BUY if direction > 0 else _Side.SELL, close)
    return stub, calls, live


def _quiet(**kw):
    return _mbar(high=100.5, low=99.5, close=100.0, **kw)


def _pnl_event(pnl):
    return _NS(instrument_id=_INSTR, realized_pnl=_NS(as_double=lambda: pnl))


def test_flat_signal_enters_both_directions():
    stub, calls, _ = _s(rsi=_LONG)
    _Strategy.on_bar(stub, _quiet())
    stub.rsi.value = _SHORT
    _Strategy.on_bar(stub, _quiet())
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(rsi=_LONG, long=True)
    _Strategy.on_bar(stub, _quiet())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=97.01, close=98.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.5, low=96.99, close=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.rsi.value = _LONG
    _Strategy.on_bar(stub, _quiet())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _quiet())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_from_actual_fill():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=102.99, low=99.5, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.01, low=99.5, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=194.01, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=193.99, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _quiet())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_profitable_exit_reverses_only_when_flat():
    stub, calls, live = _s(rsi=_SHORT, long=True)
    _Strategy.on_bar(stub, _mbar(high=101.5, low=99.5, close=101.0))
    assert calls == [("close", True)] and stub._pending_reversal == -1
    _Strategy.on_position_closed(stub, _pnl_event(5.0))  # still long in cache -> no entry
    assert not _entries(calls)
    stub._pending_reversal = -1
    _flat(live)
    _Strategy.on_position_closed(stub, _pnl_event(5.0))
    assert calls[-1] == ("enter", _Side.SELL)


def test_losing_close_starts_cooldown_and_drops_reversal():
    stub, calls, live = _s()
    stub._pending_reversal = 1
    stub._latest_close = 100.0
    _flat(live)
    _Strategy.on_position_closed(stub, _pnl_event(-1.0))
    assert stub._cooldown_remaining == stub.config.cooldown_bars and not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(rsi=_LONG, pending=True)
    _Strategy.on_bar(stub, _quiet())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
