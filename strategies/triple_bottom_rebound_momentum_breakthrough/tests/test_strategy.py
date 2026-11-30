import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_bottom_rebound_momentum_breakthrough import (
    TripleBottomReboundMomentumBreakthrough,
)
from strategies.triple_bottom_rebound_momentum_breakthrough import (
    TripleBottomReboundMomentumBreakthroughConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "fast_length": 5,
            "slow_length": 20,
            "atr_period": 14,
            "atr_factor": 2.0,
            "profit_factor": 2.0,
        }
        values.update(overrides)
        return TripleBottomReboundMomentumBreakthrough(
            TripleBottomReboundMomentumBreakthroughConfig(**values),
        )

    def test_fmz_defaults_construct_explicitly(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.fast_length, 5)
        self.assertEqual(strategy.config.slow_length, 20)
        self.assertEqual(strategy.config.atr_period, 14)
        self.assertEqual(strategy.config.atr_factor, 2.0)
        self.assertEqual(strategy.config.profit_factor, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = TripleBottomReboundMomentumBreakthroughConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_length)

    def test_ema_crosses_preserve_long_and_short_direction(self):
        strategy = self.make_strategy(fast_length=2, slow_length=3, atr_period=2)
        first = strategy._update_values(close=10.0, high=11.0, low=9.0)
        long_cross = strategy._update_values(close=12.0, high=13.0, low=11.0)
        short_cross = strategy._update_values(close=8.0, high=9.0, low=7.0)
        self.assertFalse(first["long"])
        self.assertTrue(long_cross["long"])
        self.assertFalse(long_cross["short"])
        self.assertTrue(short_cross["short"])
        self.assertFalse(short_cross["long"])

    def test_source_bottom_reset_keeps_breakout_unreachable(self):
        strategy = self.make_strategy()
        outcomes = [strategy._update_source_bottom_state(close) for close in (10.0, 9.0, 8.0, 11.0)]
        self.assertEqual(outcomes, [False, False, False, False])
        self.assertIsNone(strategy._low1)
        self.assertIsNone(strategy._low2)
        self.assertEqual(strategy._low3, 11.0)

    def test_atr_brackets_match_source_formulas(self):
        strategy = self.make_strategy(atr_factor=2.0, profit_factor=3.0)
        strategy._set_bracket(OrderSide.BUY, close=100.0, high=105.0, atr=4.0)
        self.assertEqual(strategy._stop_price, 92.0)
        self.assertEqual(strategy._take_profit_price, 112.0)
        strategy._set_bracket(OrderSide.SELL, close=100.0, high=105.0, atr=4.0)
        self.assertEqual(strategy._stop_price, 113.0)
        self.assertEqual(strategy._take_profit_price, 88.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_bottom_rebound_momentum_breakthrough import strategy as _module
from strategies.triple_bottom_rebound_momentum_breakthrough.strategy import TripleBottomReboundMomentumBreakthrough as _Strategy
from strategies.triple_bottom_rebound_momentum_breakthrough.strategy import TripleBottomReboundMomentumBreakthroughConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "triple-bottom-rebound-momentum-breakthrough"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"atr_factor": 0.001}])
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
    assert c.order_fraction == pytest.approx(1.0 * 63924.6 / (c.initial_capital * c.leverage))
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ["atr_factor"]:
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


def _s(long_sig=False, short_sig=False, *, atr=None, stop=None, tp=None, side=None, **kw):
    stub, calls, live = _stub(methods=("_rebuild_bracket", "_set_bracket", "_bracket_triggered",
                                       "_clear_bracket", "_interval_elapsed"),
                              _stop_price=stop, _take_profit_price=tp, _bracket_side=side,
                              _last_long_entry_ns=None, _last_short_entry_ns=None,
                              _bracket_args=(0.0, 0.0, None), **kw)
    stub._TWO_HOURS_NS = _Strategy._TWO_HOURS_NS
    stub.sig = {"long": long_sig, "short": short_sig, "atr": atr}
    stub._update_values = lambda **k: dict(stub.sig)
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters_and_short_enters():
    stub, calls, _ = _s(long_sig=True)
    _Strategy.on_bar(stub, _sbar())
    stub.sig.update(long=False, short=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0, ts=10**18 + 86_400 * 10**9))
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(long_sig=True, long=True, stop=90.0, tp=110.0, side=_Side.BUY)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(long_sig=True, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_atr_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _s(long=True, stop=97.0, tp=104.0, side=_Side.BUY)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=97.01, close=100.0))
    assert calls == []
    stub.sig["long"] = True
    _Strategy.on_bar(stub, _mbar(high=100.1, low=97.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_atr_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True, stop=103.0, tp=96.0, side=_Side.SELL)
    _Strategy.on_bar(stub, _mbar(high=102.99, low=99.9, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.0, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_take_profit_closes_without_latch():
    stub, calls, _ = _s(long=True, stop=97.0, tp=104.0, side=_Side.BUY)
    _Strategy.on_bar(stub, _mbar(high=104.0, low=99.9, close=100.0))
    assert calls == [("close", True)] and not stub._exit_pending


def test_restart_rebuilds_brackets_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0, atr=4.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=192.01, close=200.0))
    assert calls == [] and stub._stop_price == pytest.approx(192.0)
    assert stub._take_profit_price == pytest.approx(208.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=192.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_atr_or_record_is_closed():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _s(long=True, record=False, atr=4.0)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(long_sig=True, short=True, stop=110.0, tp=90.0, side=_Side.SELL)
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
