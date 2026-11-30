from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.renko_reversal_price_breakout import RenkoReversalPriceBreakoutStrategy
from strategies.renko_reversal_price_breakout import RenkoReversalPriceBreakoutStrategyConfig
from strategies.renko_reversal_price_breakout.strategy import Candle
from strategies.renko_reversal_price_breakout.strategy import reversal_signal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class RenkoReversalSignalTests(unittest.TestCase):
    def test_detects_exact_fmz_buy_pattern(self) -> None:
        candles = [
            Candle(open=11.0, close=10.0),
            Candle(open=10.0, close=11.0),
            Candle(open=11.0, close=12.0),
            Candle(open=12.0, close=13.0),
            Candle(open=13.0, close=14.0),
        ]

        self.assertEqual(reversal_signal(candles), "buy")

    def test_detects_exact_fmz_sell_pattern(self) -> None:
        candles = [
            Candle(open=10.0, close=11.0),
            Candle(open=11.0, close=10.0),
            Candle(open=10.0, close=9.0),
            Candle(open=9.0, close=8.0),
            Candle(open=8.0, close=7.0),
        ]

        self.assertEqual(reversal_signal(candles), "sell")

    def test_rejects_doji_and_incomplete_history(self) -> None:
        doji_pattern = [
            Candle(open=11.0, close=10.0),
            Candle(open=10.0, close=11.0),
            Candle(open=11.0, close=12.0),
            Candle(open=12.0, close=13.0),
            Candle(open=14.0, close=14.0),
        ]

        self.assertIsNone(reversal_signal(doji_pattern))
        self.assertIsNone(reversal_signal(doji_pattern[:4]))


class RenkoReversalPackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RenkoReversalPriceBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            warmup_days=1,
        )

        self.assertEqual(float(config.order_fraction), 0.639246)
        self.assertEqual(int(config.warmup_days), 1)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        InstrumentId.from_str(strategy["instrument_id"])
        BarType.from_str(strategy["bar_type"])
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["order_fraction"], 0)
        self.assertGreaterEqual(strategy["warmup_days"] * 24, 4)

    def test_package_exports_and_discovery(self) -> None:
        descriptor = resolve_strategy("renko_reversal_price_breakout")

        self.assertIs(descriptor.strategy_cls, RenkoReversalPriceBreakoutStrategy)
        self.assertIs(descriptor.config_cls, RenkoReversalPriceBreakoutStrategyConfig)

    def test_marketplace_uses_assigned_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        manifest = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["slug"], "renko-reversal-price-breakout")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.renko_reversal_price_breakout import strategy as _module
from strategies.renko_reversal_price_breakout.strategy import RenkoReversalPriceBreakoutStrategy as _Strategy
from strategies.renko_reversal_price_breakout.strategy import RenkoReversalPriceBreakoutStrategyConfig as _Config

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
    assert event["strategy_slug"] == "renko-reversal-price-breakout"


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
    {'order_fraction': 0.9},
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


_BIND = ("on_bar", "_latch_exit", "_average_entry", "_risk_exit_hit", "_has_pending", "_flip",
         "on_position_closed", "_is_flat")


def _run(stub, signal, bar=None):
    stub._to_candle = lambda b: None
    stub._history = []
    with _patch.object(_module, "reversal_signal", return_value=signal):
        stub.on_bar(bar or _vbar())


def _rstub(**kw):
    return _stub(bind=_BIND, _active_side=None, **kw)


def test_flat_signal_enters():
    stub, calls, _ = _rstub()
    _run(stub, "buy")
    assert calls == [("enter", _Side.BUY)] and stub._active_side == "buy"


def test_same_side_signal_does_not_add():
    stub, calls, _ = _rstub(long=True)
    _run(stub, "buy")
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _rstub(short=True)
    _run(stub, "buy")
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _rstub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=95.01))
    assert calls == []
    _run(stub, "sell", _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, "sell")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "sell")
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.SELL)


def test_short_stop_loss():
    stub, calls, _ = _rstub(short=True, avg=100.0)
    _run(stub, None, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _rstub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_stop():
    stub, calls, _ = _rstub(long=True, avg=200.0)
    _run(stub, None, _vbar(high=201.0, low=190.5, close=195.0))
    assert calls == []
    _run(stub, None, _vbar(high=201.0, low=190.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _rstub(pending=True)
    _run(stub, "buy")
    assert calls == []


def test_order_fraction_maps_fixed_one_btc_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(63924.6, rel=1e-5)
