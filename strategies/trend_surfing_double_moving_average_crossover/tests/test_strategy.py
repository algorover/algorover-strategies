import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trend_surfing_double_moving_average_crossover import (
    TrendSurfingDoubleMovingAverageCrossover,
    TrendSurfingDoubleMovingAverageCrossoverConfig,
)
from strategies.trend_surfing_double_moving_average_crossover.strategy import evaluate_signal


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TrendSurfingDoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            roc_length=14,
            rsi_length=14,
            risk_percentage=1.0,
        )
        strategy = TrendSurfingDoubleMovingAverageCrossover(config)
        self.assertEqual(strategy.config.fast_length, 9)
        self.assertEqual(strategy.config.slow_length, 21)
        self.assertEqual(strategy.config.order_fraction, 0.00075065)

    def test_signal_direction_and_filters_match_source(self):
        common = {
            "previous_fast": 10.0,
            "previous_slow": 10.0,
            "ema_200": 9.0,
        }
        self.assertEqual(
            evaluate_signal(**common, fast=11.0, slow=10.0, roc=1.0, close=12.0, rsi=56.0),
            (True, False),
        )
        self.assertEqual(
            evaluate_signal(
                previous_fast=10.0,
                previous_slow=10.0,
                fast=9.0,
                slow=10.0,
                roc=-1.0,
                close=8.0,
                ema_200=9.0,
                rsi=44.0,
            ),
            (False, True),
        )
        self.assertEqual(
            evaluate_signal(**common, fast=11.0, slow=10.0, roc=0.0, close=12.0, rsi=56.0),
            (False, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = TrendSurfingDoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_length=values["fast_length"],
            slow_length=values["slow_length"],
            roc_length=values["roc_length"],
            rsi_length=values["rsi_length"],
            risk_percentage=values["risk_percentage"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, 200)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "trend_surfing_double_moving_average_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TrendSurfingDoubleMovingAverageCrossover)
        self.assertIs(descriptor.config_cls, TrendSurfingDoubleMovingAverageCrossoverConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trend_surfing_double_moving_average_crossover import strategy as _module
from strategies.trend_surfing_double_moving_average_crossover.strategy import TrendSurfingDoubleMovingAverageCrossover as _Strategy
from strategies.trend_surfing_double_moving_average_crossover.strategy import TrendSurfingDoubleMovingAverageCrossoverConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "trend-surfing-double-moving-average-crossover"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    c = strategy.config
    assert c.order_fraction == pytest.approx(1.0 * 75.065 / (c.initial_capital * c.leverage))
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ["stop_loss_pct", "risk_percentage"]:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    ns = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    ns.instrument_id = _INSTR
    for key, value in (cfg or {}).items():
        setattr(ns, key, value)
    stub = _NS(
        id="S-1", signal_bar_type=full.bar_type, instrument=object(), config=ns,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      is_flat=lambda i: not (live["long"] or live["short"])),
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
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG, _SHORT, _NONE = (True, False), (False, True), (False, False)


def _s(signal=_NONE, *, stop=0.0, tp=0.0, **kw):
    stub, calls, live = _stub(methods=("_bracket_hit", "_clear_bracket", "_refresh_bracket"),
                              _atr=_NS(value=None), _entry_reference=0.0, _stop_price=stop,
                              _take_profit_price=tp, **kw)
    stub.signal = signal
    stub._advance = lambda *a, **k: stub.signal
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters_and_short_enters():
    stub, calls, _ = _s(_LONG)
    _Strategy.on_bar(stub, _sbar())
    stub.signal = _SHORT
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(_LONG, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_source_bracket_closes_without_latch():
    stub, calls, _ = _s(long=True, stop=99.0, tp=101.0)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.01, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.0, close=100.0))
    assert calls == [("close", True)] and not stub._exit_pending


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=95.01, close=100.0))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=100.1, low=95.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=104.99, low=99.9, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=190.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.1, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(_LONG, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())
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

if __name__ == "__main__":
    unittest.main()
