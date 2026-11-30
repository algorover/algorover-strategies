from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import ReversalRsiTrendTrackingEtfTradingConfig
from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import SourceEma
from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import exit_crossover
from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import long_entry_signal


class SourceSignalTest(unittest.TestCase):
    def test_entry_preserves_all_strict_source_conditions(self) -> None:
        values = {
            "close": 101.0,
            "ema": 100.0,
            "rsi_values": (50.0, 40.0, 20.0, 9.0),
            "todays_min_rsi": 10.0,
            "day3_rsi_max": 60.0,
        }
        self.assertTrue(long_entry_signal(**values))
        self.assertFalse(long_entry_signal(**(values | {"close": 100.0})))
        self.assertFalse(
            long_entry_signal(**(values | {"rsi_values": (60.0, 40.0, 20.0, 9.0)}))
        )
        self.assertFalse(
            long_entry_signal(**(values | {"rsi_values": (50.0, 40.0, 20.0, 10.0)}))
        )
        self.assertFalse(
            long_entry_signal(**(values | {"rsi_values": (50.0, 40.0, 40.0, 9.0)}))
        )

    def test_exit_requires_strict_crossover(self) -> None:
        self.assertTrue(exit_crossover(70.0, 70.1, 70.0))
        self.assertTrue(exit_crossover(69.9, 70.1, 70.0))
        self.assertFalse(exit_crossover(70.1, 71.0, 70.0))
        self.assertFalse(exit_crossover(69.0, 70.0, 70.0))

    def test_source_defaults_construct_explicitly(self) -> None:
        config = ReversalRsiTrendTrackingEtfTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"
            ),
            rsi_length=2,
            todays_min_rsi=10.0,
            day3_rsi_max=60.0,
            exit_rsi=70.0,
            warmup_days=1,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_length, 2)
        self.assertEqual(config.todays_min_rsi, 10.0)
        self.assertEqual(config.day3_rsi_max, 60.0)
        self.assertEqual(config.exit_rsi, 70.0)


class SourceIndicatorTest(unittest.TestCase):
    def test_ema_uses_first_value_seed_and_recursive_alpha(self) -> None:
        ema = SourceEma(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)
        self.assertEqual(ema.update(14.0), 13.0)


class RecommendedPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        config = ReversalRsiTrendTrackingEtfTradingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            rsi_length=strategy["rsi_length"],
            todays_min_rsi=strategy["todays_min_rsi"],
            day3_rsi_max=strategy["day3_rsi_max"],
            exit_rsi=strategy["exit_rsi"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(market["venue"], "BINANCE")
        self.assertFalse(payload["backtest"]["download"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.reversal_rsi_trend_tracking_etf_trading_strategy import strategy as _module
from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import ReversalRsiTrendTrackingEtfTradingStrategy as _Strategy
from strategies.reversal_rsi_trend_tracking_etf_trading_strategy.strategy import ReversalRsiTrendTrackingEtfTradingConfig as _Config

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
    assert event["strategy_slug"] == "reversal-rsi-trend-tracking-etf-trading-strategy"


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
    {'order_fraction': 0.0001},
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


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


from collections import deque as _deque

_BIND = ("_process_bar", "_latch_exit", "_average_entry", "_risk_exit_hit", "_has_pending",
         "_submit_long_entry")


def _rstub(**kw):
    stub, calls, state = _stub(bind=_BIND, **kw)
    stub.ema = _NS(update=lambda c: 50.0)
    stub.rsi = _NS(update_raw=lambda c: None, initialized=True, value=0.05)
    stub._rsi_values = _deque([50.0, 40.0, 20.0], maxlen=4)
    stub._qty = lambda price: calls.append(("size", price)) or 1.0
    stub.order_factory = _NS(market=lambda **kw: _NS(**kw))
    stub.submit_order = lambda order: calls.append(("enter", order.order_side))
    return stub, calls, state


def _run(stub, *, entry=False, exit_=False, bar=None):
    with _patch.object(_module, "long_entry_signal", return_value=entry), \
            _patch.object(_module, "exit_crossover", return_value=exit_):
        stub._process_bar(bar or _vbar(), allow_orders=True)


def test_flat_entry_signal_sizes_and_enters():
    stub, calls, _ = _rstub()
    _run(stub, entry=True)
    assert calls == [("size", 100.0), ("enter", _Side.BUY)]


def test_long_does_not_add_and_pending_blocks_entry():
    stub, calls, _ = _rstub(long=True)
    _run(stub, entry=True)
    assert calls == []
    stub, calls, _ = _rstub(pending=True)
    _run(stub, entry=True)
    assert calls == []


def test_rsi_exit_closes_reduce_only():
    stub, calls, _ = _rstub(long=True)
    _run(stub, exit_=True)
    assert calls == [("close", True)] and not stub._exit_pending


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _rstub(long=True, avg=100.0)
    _run(stub, bar=_vbar(low=95.01))
    assert calls == []
    _run(stub, entry=True, bar=_vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, entry=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, entry=True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _rstub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_stop():
    stub, calls, _ = _rstub(long=True, avg=200.0)
    _run(stub, bar=_vbar(high=201.0, low=190.5, close=195.0))
    assert calls == []
    _run(stub, bar=_vbar(high=201.0, low=190.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_order_fraction_maps_fixed_one_hype_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(61.133, rel=1e-4)
