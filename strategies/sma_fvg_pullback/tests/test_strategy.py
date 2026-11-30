from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.sma_fvg_pullback as package
from strategies.sma_fvg_pullback.strategy import SmaFvgPullbackConfig
from strategies.sma_fvg_pullback.strategy import crossover_decision
from strategies.sma_fvg_pullback.strategy import update_fvg_bounds


class FvgBoundsTest(unittest.TestCase):
    def test_engulfing_bar_replaces_persistent_bounds(self) -> None:
        bounds = update_fvg_bounds(
            95.0,
            105.0,
            current_low=90.0,
            current_high=110.0,
            prior_low=92.0,
            prior_high=108.0,
        )
        self.assertEqual(bounds, (90.0, 110.0))

    def test_valuewhen_truthiness_updates_bounds_after_first_match(self) -> None:
        bounds = update_fvg_bounds(
            95.0,
            105.0,
            current_low=96.0,
            current_high=104.0,
            prior_low=94.0,
            prior_high=106.0,
        )
        self.assertEqual(bounds, (96.0, 104.0))

    def test_no_prior_match_keeps_bounds_uninitialized(self) -> None:
        bounds = update_fvg_bounds(
            None,
            None,
            current_low=96.0,
            current_high=104.0,
            prior_low=94.0,
            prior_high=106.0,
        )
        self.assertEqual(bounds, (None, None))


class CrossoverDecisionTest(unittest.TestCase):
    def test_bullish_cross_enters_when_low_reaches_fvg_low(self) -> None:
        result = crossover_decision(
            [10.0, 10.0, 10.0, 10.0, 12.0],
            current_low=8.0,
            current_high=13.0,
            fvg_low=8.0,
            fvg_high=13.0,
            sma_short_length=2,
            sma_long_length=4,
        )
        self.assertEqual(result.crossover_direction, "LONG")
        self.assertEqual(result.entry_direction, "LONG")

    def test_bullish_cross_exits_short_without_unqualified_long_entry(self) -> None:
        result = crossover_decision(
            [10.0, 10.0, 10.0, 10.0, 12.0],
            current_low=9.0,
            current_high=13.0,
            fvg_low=8.0,
            fvg_high=13.0,
            sma_short_length=2,
            sma_long_length=4,
        )
        self.assertEqual(result.crossover_direction, "LONG")
        self.assertIsNone(result.entry_direction)

    def test_bearish_cross_enters_when_high_reaches_fvg_high(self) -> None:
        result = crossover_decision(
            [10.0, 10.0, 10.0, 10.0, 8.0],
            current_low=7.0,
            current_high=12.0,
            fvg_low=7.0,
            fvg_high=12.0,
            sma_short_length=2,
            sma_long_length=4,
        )
        self.assertEqual(result.crossover_direction, "SHORT")
        self.assertEqual(result.entry_direction, "SHORT")

    def test_requires_long_sma_history_plus_previous_bar(self) -> None:
        result = crossover_decision(
            [10.0, 10.0, 10.0, 12.0],
            current_low=8.0,
            current_high=13.0,
            fvg_low=8.0,
            fvg_high=13.0,
            sma_short_length=2,
            sma_long_length=4,
        )
        self.assertIsNone(result.crossover_direction)
        self.assertIsNone(result.entry_direction)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_numeric_defaults(self) -> None:
        config = SmaFvgPullbackConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(config.sma_short_length, 8)
        self.assertEqual(config.sma_long_length, 20)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = SmaFvgPullbackConfig(**strategy_payload)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.sma_long_length, config.sma_short_length)
        self.assertGreaterEqual(config.warmup_days, config.sma_long_length + 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_fvg_pullback import strategy as _module
from strategies.sma_fvg_pullback.strategy import SmaFvgPullback as _Strategy
from strategies.sma_fvg_pullback.strategy import SmaFvgPullbackConfig as _Config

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
    assert event["strategy_slug"] == "sma-fvg-pullback"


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
    {'order_fraction': 0.001},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0007506500000000001)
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


from strategies.sma_fvg_pullback.strategy import CrossoverDecision as _Decision


def _s(cross=None, entry=None, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_has_orders"), pending_entry=None, **kw)
    stub.config.bar_type = "BT"
    stub._update_state = lambda bar: None
    stub.decision = _Decision(cross, entry)
    stub._current_decision = lambda: stub.decision
    stub._submit_market = lambda side, price: calls.append(("enter", side))
    stub._latch_exit = _MethodType(_Strategy._latch_exit, stub)
    return stub, calls, live


def test_flat_qualified_signal_enters():
    stub, calls, _ = _s(cross="SHORT", entry="SHORT")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_unqualified_cross_does_not_enter():
    stub, calls, _ = _s(cross="LONG")
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(cross="LONG", entry="LONG", long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=91.0, low=90.01, close=90.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=91.0, low=90.0, close=90.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.decision = _Decision("LONG", "LONG")
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=109.99, low=109.0, close=109.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=110.0, low=109.0, close=109.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=181.0, low=180.01, close=180.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=181.0, low=180.0, close=180.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(cross="LONG", entry="LONG", short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub.pending_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub.pending_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub.pending_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_unqualified_opposite_cross_only_closes():
    stub, calls, _ = _s(cross="LONG", short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub.pending_entry is None


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(cross="LONG", entry="LONG", pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
