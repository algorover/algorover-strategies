import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trading_the_equity_curve_position_sizing_example import (
    TradingTheEquityCurvePositionSizingExample,
)
from strategies.trading_the_equity_curve_position_sizing_example import (
    TradingTheEquityCurvePositionSizingExampleConfig,
)
from strategies.trading_the_equity_curve_position_sizing_example.strategy import _SignalState
from strategies.trading_the_equity_curve_position_sizing_example.strategy import _size_multiplier


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = TradingTheEquityCurvePositionSizingExampleConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )

        self.assertTrue(config.use_equity_curve_sizing)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.slow_equity_period, 25)
        self.assertEqual(config.fast_equity_period, 9)
        self.assertTrue(config.use_fast_slow_equity)
        self.assertEqual(config.size_adjustment_mode, "reduce")
        self.assertEqual(config.size_adjustment_percent, 50.0)
        self.assertEqual(config.cmo_length, 9)
        self.assertEqual(config.cmo_signal_length, 10)
        self.assertEqual(config.supertrend_atr_period, 10)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.momentum_length, 12)

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(config_path.read_text(encoding="utf-8"))
        values = document["strategy"]
        config = TradingTheEquityCurvePositionSizingExampleConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )

        self.assertIsInstance(TradingTheEquityCurvePositionSizingExample(config), TradingTheEquityCurvePositionSizingExample)
        self.assertEqual(document["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(document["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_signal_helper_reports_cmo_cross_and_double_momentum(self):
        state = _SignalState(cmo_length=2, cmo_signal_length=2, momentum_length=2)
        results = [state.update(close) for close in (10.0, 9.0, 8.0, 7.0, 9.0)]

        crossed_up, crossed_down, momentum, momentum_change = results[-1]
        self.assertTrue(crossed_up)
        self.assertFalse(crossed_down)
        self.assertGreater(momentum, 0.0)
        self.assertGreater(momentum_change, 0.0)

    def test_default_equity_rule_reduces_position_notional(self):
        config = TradingTheEquityCurvePositionSizingExampleConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = TradingTheEquityCurvePositionSizingExample(config)
        strategy._equity_values.extend([100000.0] * 16 + [90000.0] * 9)

        self.assertTrue(strategy._equity_downtrend(90000.0))
        self.assertEqual(_size_multiplier(config, True), 0.5)
        self.assertEqual(_size_multiplier(config, False), 1.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trading_the_equity_curve_position_sizing_example import strategy as _module
from strategies.trading_the_equity_curve_position_sizing_example.strategy import TradingTheEquityCurvePositionSizingExample as _Strategy
from strategies.trading_the_equity_curve_position_sizing_example.strategy import TradingTheEquityCurvePositionSizingExampleConfig as _Config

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
    assert event["strategy_slug"] == "trading-the-equity-curve-position-sizing-example"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"size_adjustment_percent": 100.0}])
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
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



def _s(signal=(False, False), **kw):
    """signal = (long_entry, short_entry) via CMO cross + confirmations."""
    stub, calls, live = _stub(cfg={"bar_type": "BT"}, **kw)
    stub._strategy_equity = lambda: 100000.0
    stub._equity_downtrend = lambda equity: False
    stub.atr = _NS(initialized=True)

    def update(bar, equity):
        long_entry, short_entry = stub.signal
        if long_entry:
            return True, False, 1.0, 1.0, 90.0, -1
        if short_entry:
            return False, True, -1.0, -1.0, 110.0, 1
        return False, False, 0.0, 0.0, 100.0, 1

    stub._update_indicators = update
    stub.signal = signal
    return stub, calls, live


_LONG, _SHORT, _NONE = (True, False), (False, True), (False, False)


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)]


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 100.0 * (100.0 - pct) / 100.0
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=edge + 0.01, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=100.1, low=edge, close=100.0))
    assert calls[-2:] == [("cancel",), ("close", True)] and stub._exit_pending
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 100.0 * (100.0 + pct) / 100.0
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=edge - 0.01, low=99.9, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    _Strategy.on_bar(stub, _mbar(high=edge, low=99.9, close=100.0))
    assert calls[-2:] == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=edge + 0.01, close=200.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    _Strategy.on_bar(stub, _mbar(high=200.1, low=edge, close=200.0))
    assert calls[-2:] == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_equity_downtrend_scales_size_by_bounded_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0)
    stub._downtrend_active = True
    reduced = _size(stub)
    _event(capsys)
    stub._downtrend_active = False
    full = _size(stub)
    _event(capsys)
    assert float(reduced) == pytest.approx(float(full) / 2, abs=0.01)


def test_increase_mode_must_fit_envelope():
    with pytest.raises(ValueError):
        _Strategy(_v3_config(size_adjustment_mode="increase", size_adjustment_percent=50.0))
    _Strategy(_v3_config(size_adjustment_mode="increase", size_adjustment_percent=50.0,
                         max_total_exposure_fraction=0.18))


def test_entry_records_downtrend_state():
    stub, calls, _ = _s(signal=_LONG)
    stub._equity_downtrend = lambda equity: True
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)] and stub._downtrend_active is True


if __name__ == "__main__":
    unittest.main()
