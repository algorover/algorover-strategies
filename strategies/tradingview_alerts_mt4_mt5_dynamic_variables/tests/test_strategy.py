from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.tradingview_alerts_mt4_mt5_dynamic_variables.strategy import (
    StochasticSignalEngine,
    TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig,
    evaluate_stochastic_crossover,
)


class StochasticDecisionTest(unittest.TestCase):
    def test_long_crossover_uses_lower_of_bar_and_latest_pivot(self) -> None:
        decision = evaluate_stochastic_crossover(
            previous_k=35.0,
            previous_d=40.0,
            k=45.0,
            d=42.0,
            current_low=98.0,
            current_high=105.0,
            pivot_low=99.0,
            pivot_high=106.0,
        )
        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.enter_short)
        self.assertEqual(decision.stop_price, 98.0)

    def test_short_crossover_requires_k_above_lower_threshold(self) -> None:
        accepted = evaluate_stochastic_crossover(
            previous_k=55.0,
            previous_d=50.0,
            k=42.0,
            d=45.0,
            current_low=95.0,
            current_high=103.0,
            pivot_low=94.0,
            pivot_high=102.0,
        )
        blocked = evaluate_stochastic_crossover(
            previous_k=25.0,
            previous_d=20.0,
            k=20.0,
            d=22.0,
            current_low=95.0,
            current_high=103.0,
            pivot_low=94.0,
            pivot_high=102.0,
        )
        self.assertTrue(accepted.enter_short)
        self.assertEqual(accepted.stop_price, 103.0)
        self.assertFalse(blocked.enter_short)

    def test_signal_engine_confirms_pivot_after_right_bar(self) -> None:
        engine = StochasticSignalEngine(k_period=1, d_period=1, smooth_k=1)
        engine.update(high=10.0, low=6.0, close=8.0)
        engine.update(high=12.0, low=5.0, close=9.0)
        engine.update(high=11.0, low=7.0, close=8.0)
        self.assertEqual(engine.last_pivot_high, 12.0)
        self.assertEqual(engine.last_pivot_low, 5.0)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            take_profit_distance=400,
            partial_profit_distance=150,
            k_period=13,
            d_period=3,
            smooth_k=4,
        )
        self.assertEqual(config.take_profit_distance, 400)
        self.assertEqual(config.partial_profit_distance, 150)
        self.assertEqual((config.k_period, config.d_period, config.smooth_k), (13, 3, 4))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.take_profit_distance, config.partial_profit_distance)
        required_bars = config.k_period + config.smooth_k + config.d_period - 2
        self.assertGreaterEqual(config.warmup_days * 96, required_bars)

    def test_local_discovery_resolves_public_classes(self) -> None:
        descriptor = resolve_strategy(
            "tradingview_alerts_mt4_mt5_dynamic_variables", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.config_cls,
            TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig,
        )
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "TradingviewAlertsMt4Mt5DynamicVariablesStrategy",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.tradingview_alerts_mt4_mt5_dynamic_variables import strategy as _module
from strategies.tradingview_alerts_mt4_mt5_dynamic_variables.strategy import TradingviewAlertsMt4Mt5DynamicVariablesStrategy as _Strategy
from strategies.tradingview_alerts_mt4_mt5_dynamic_variables.strategy import TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTR = "X-PERP.BINANCE"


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
    stub = _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    return stub


_PRICE = 100.0


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, _PRICE)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=_PRICE)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (_PRICE * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "tradingview-alerts-mt4-mt5-dynamic-variables"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage == 1.0
    # 1 SOL x median SOLUSDT close 76.23 (2026-06-13..2026-09-11) / 100000.
    assert strategy.config.order_fraction == pytest.approx(76.23 / 100000.0)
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


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short, id="P-1",
                              quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, **(cfg or {})})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      net_position=lambda i: 1.0 if live["long"] else (-1.0 if live["short"] else 0.0)),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name) and name not in extra:
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from strategies.tradingview_alerts_mt4_mt5_dynamic_variables.strategy import StochasticDecision as _Decision


def _s(decision=None, **kw):
    stub, calls, live = _stub(**kw)
    stub.signal = _NS(update=lambda **k: stub.decision)
    stub.decision = decision or _Decision()
    stub.pending_side = None
    stub.pending_stop = None
    stub.active_stop = None
    stub.partial_taken = False
    stub._submit_entry = lambda side, stop, price: calls.append(("enter", side))
    stub._process_protective_exit = lambda bar, position: False
    stub.close_position = lambda position, reduce_only: calls.append(("close", reduce_only))
    stub._open_position = lambda: live["positions"][0] if live["positions"] else None
    return stub, calls, live


def _run(stub, bar):
    _Strategy._process_bar(stub, bar, allow_orders=True)


_LONG = _Decision(enter_long=True, stop_price=95.0)
_SHORT = _Decision(enter_short=True, stop_price=105.0)
_FLAT_BAR = dict(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters():
    stub, calls, _ = _s(_LONG)
    _run(stub, _mbar(**_FLAT_BAR))
    assert calls == [("enter", _Side.BUY)]


def test_open_position_same_side_does_not_add():
    stub, calls, _ = _s(_LONG, long=True)
    _run(stub, _mbar(**_FLAT_BAR))
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(_LONG, pending=True)
    _run(stub, _mbar(**_FLAT_BAR))
    assert not _entries(calls)


def test_opposite_signal_closes_first_and_enters_only_when_flat():
    stub, calls, live = _s(_SHORT, long=True)
    _run(stub, _mbar(**_FLAT_BAR))
    assert calls == [("close", True)] and stub.pending_side == _Side.SELL
    stub.decision = _Decision()
    live["pending"] = True
    _flat(live)
    _run(stub, _mbar(**_FLAT_BAR))
    assert not _entries(calls)
    live["pending"] = False
    _run(stub, _mbar(**_FLAT_BAR))
    assert calls[-1] == ("enter", _Side.SELL)


def test_loss_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _s(long=True)
    _run(stub, _mbar(high=100.1, low=95.01, close=96.0))
    assert calls == []
    _run(stub, _mbar(high=100.1, low=95.0, close=96.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.decision = _LONG
    _run(stub, _mbar(**_FLAT_BAR))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub, _mbar(**_FLAT_BAR))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary_from_restart_avg():
    stub, calls, _ = _s(short=True, avg=200.0)
    _run(stub, _mbar(high=209.99, low=199.9, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=210.0, low=199.9, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _run(stub, _mbar(**_FLAT_BAR))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
