from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_long_reversal import __all__
from strategies.macd_long_reversal.strategy import MacdLongReversal
from strategies.macd_long_reversal.strategy import MacdLongReversalConfig
from strategies.macd_long_reversal.strategy import _MacdHistogram
from strategies.macd_long_reversal.strategy import long_entry_signal
from strategies.macd_long_reversal.strategy import long_exit_signal


class SignalTest(unittest.TestCase):
    def test_entry_requires_two_consecutive_histogram_increases(self) -> None:
        self.assertTrue(long_entry_signal(-2.0, -1.0, 0.5))
        self.assertTrue(long_entry_signal(1.0, 2.0, 3.0))
        self.assertFalse(long_entry_signal(-2.0, -1.0, -1.0))
        self.assertFalse(long_entry_signal(-1.0, -2.0, 0.5))

    def test_exit_compares_current_histogram_with_two_bars_ago(self) -> None:
        self.assertTrue(long_exit_signal(2.0, 1.0))
        self.assertFalse(long_exit_signal(2.0, 2.0))
        self.assertFalse(long_exit_signal(2.0, 3.0))


class IndicatorTest(unittest.TestCase):
    def test_default_indicator_warms_with_three_histogram_values(self) -> None:
        indicator = _MacdHistogram(6, 26, 9)
        for close in range(36):
            indicator.update_raw(float(close + 1))
        self.assertTrue(indicator.initialized)
        self.assertEqual(len(indicator.latest_three()), 3)

    def test_signal_line_is_simple_moving_average(self) -> None:
        indicator = _MacdHistogram(2, 3, 2)
        for close in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            indicator.update_raw(close)
        self.assertTrue(indicator.initialized)
        latest_macd = indicator._macd_values[-1]
        expected_signal = sum(indicator._macd_values) / 2
        self.assertAlmostEqual(indicator.latest_three()[-1], latest_macd - expected_signal)

    def test_reset_clears_indicator_state(self) -> None:
        indicator = _MacdHistogram(2, 3, 2)
        for close in (1.0, 2.0, 3.0, 4.0):
            indicator.update_raw(close)
        indicator.reset()
        self.assertFalse(indicator.initialized)


class ConfigTest(unittest.TestCase):
    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = MacdLongReversalConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            fast_period=6,
            slow_period=26,
            signal_period=9,
            warmup_days=40,
        )
        self.assertEqual(int(config.fast_period), 6)
        self.assertEqual(int(config.slow_period), 26)
        self.assertEqual(int(config.signal_period), 9)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MacdLongReversalConfig(**strategy)
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreater(config.warmup_days, 0)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["MacdLongReversal", "MacdLongReversalConfig"])
        self.assertTrue(issubclass(MacdLongReversalConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdLongReversal, Strategy))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_long_reversal import strategy as _module
from strategies.macd_long_reversal.strategy import MacdLongReversal as _Strategy
from strategies.macd_long_reversal.strategy import MacdLongReversalConfig as _Config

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
    assert event["strategy_slug"] == "macd-long-reversal"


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
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 150.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1 * 63924.6 / 100000)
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


# --- Behaviour: entries, loss exit latch, restart and reversal --------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"
_LONG = (1.0, 2.0, 3.0)
_SHORT = None
_NONE = (1.0, 1.0, 1.0)


def _behaviour_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in {"indicator": _NS(update_raw=lambda v: None, initialized=True, latest_three=lambda: (0, 0, 0))}.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side)) or True
    for name in ['_has_pending', '_latch_exit', '_open_position', '_stop_hit', 'on_bar']:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, signals, bar=None):
    stub.indicator.latest_three = lambda: signals
    stub.on_bar(bar or _vbar())


def _flat(state):
    state.update(long=False, short=False, positions=[])


def test_flat_signal_enters():
    stub, calls, _ = _behaviour_stub()
    _run(stub, _LONG)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _behaviour_stub(pending=True)
    _run(stub, _LONG)
    assert not [c for c in calls if c[0] == "enter"]


def test_loss_exit_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _behaviour_stub(long=True, avg=100.0)
    _run(stub, _NONE, _vbar(low=90.01))
    assert calls == []
    _run(stub, _LONG, _vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, _LONG)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _LONG)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _behaviour_stub(long=True, avg=200.0)
    _run(stub, _NONE, _vbar(low=180.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, _NONE, _vbar(low=180.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _behaviour_stub(long=True, record=False)
    _run(stub, _NONE)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_histogram_exit_latches():
    stub, calls, _ = _behaviour_stub(long=True)
    _run(stub, (3.0, 2.0, 1.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
