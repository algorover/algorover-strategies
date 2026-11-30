import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.parabolic_sar_ema_trend import ParabolicSarEmaTrend
from strategies.parabolic_sar_ema_trend import ParabolicSarEmaTrendConfig
from strategies.parabolic_sar_ema_trend.strategy import _ExponentialMovingAverage
from strategies.parabolic_sar_ema_trend.strategy import _ParabolicSar
from strategies.parabolic_sar_ema_trend.strategy import _bar_signal


class SourceBehaviorTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self):
        config = ParabolicSarEmaTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_period=100,
            ema_offset_pct=0.0,
            sar_start=0.015,
            sar_increment=0.005,
            sar_maximum=0.2,
        )
        self.assertEqual(config.ema_period, 100)
        self.assertEqual(config.ema_offset_pct, 0.0)
        self.assertEqual(config.sar_start, 0.015)
        self.assertEqual(config.sar_increment, 0.005)
        self.assertEqual(config.sar_maximum, 0.2)

    def test_long_entry_uses_current_sar_and_ema_offset(self):
        signal = _bar_signal(
            high=111.0,
            low=105.0,
            close=110.0,
            prior_high=99.0,
            prior_low=94.0,
            sar=100.0,
            prior_sar=101.0,
            older_sar=102.0,
            ema=108.0,
            ema_offset_pct=1.0,
        )
        self.assertEqual(signal, (True, False, OrderSide.BUY))

    def test_short_entry_and_reversal_follow_source_indexing(self):
        signal = _bar_signal(
            high=105.0,
            low=89.0,
            close=90.0,
            prior_high=108.0,
            prior_low=101.0,
            sar=110.0,
            prior_sar=100.0,
            older_sar=99.0,
            ema=95.0,
            ema_offset_pct=0.0,
        )
        self.assertEqual(signal, (False, True, OrderSide.SELL))

    def test_entry_is_filtered_when_close_does_not_clear_ema(self):
        signal = _bar_signal(
            high=106.0,
            low=105.0,
            close=105.5,
            prior_high=100.0,
            prior_low=95.0,
            sar=101.0,
            prior_sar=102.0,
            older_sar=103.0,
            ema=105.0,
            ema_offset_pct=1.0,
        )
        self.assertEqual(signal, (True, False, None))

    def test_indicators_initialize_with_source_parameters(self):
        ema = _ExponentialMovingAverage(100)
        for value in range(1, 101):
            ema.update(float(value))
        self.assertTrue(ema.initialized)
        sar = _ParabolicSar(0.015, 0.005, 0.2)
        self.assertIsNone(sar.update(11.0, 9.0, 10.0))
        self.assertEqual(sar.update(12.0, 10.0, 11.0), 9.0)


class PackageTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = ParabolicSarEmaTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ema_period=strategy_values["ema_period"],
            ema_offset_pct=strategy_values["ema_offset_pct"],
            sar_start=strategy_values["sar_start"],
            sar_increment=strategy_values["sar_increment"],
            sar_maximum=strategy_values["sar_maximum"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.ema_period)
        self.assertLessEqual(config.sar_start, config.sar_maximum)
        self.assertIsInstance(ParabolicSarEmaTrend(config), ParabolicSarEmaTrend)

    def test_rejects_sar_start_above_maximum(self):
        config = ParabolicSarEmaTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sar_start=0.3,
            sar_maximum=0.2,
        )
        with self.assertRaisesRegex(ValueError, "sar_start"):
            ParabolicSarEmaTrend(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.parabolic_sar_ema_trend import strategy as _module
from strategies.parabolic_sar_ema_trend.strategy import ParabolicSarEmaTrend as _Strategy
from strategies.parabolic_sar_ema_trend.strategy import ParabolicSarEmaTrendConfig as _Config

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
    assert event["strategy_slug"] == "parabolic-sar-ema-trend"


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
    {'order_fraction': 0.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01860175)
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


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    side = {1: _Side.BUY, -1: _Side.SELL, 0: None}[direction]
    stub._advance = lambda bar: (False, False, side)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _flip_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_sar_crossover_without_entry_closes_reduce_only():
    stub, calls, _ = _flip_stub(short=True)
    stub._advance = lambda bar: (True, False, None)
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and stub._deferred_entry is None


def test_on_stop_cancels_and_closes_reduce_only():
    calls = []
    stub = _NS(config=_NS(instrument_id=_INSTRUMENT), signal_bar_type="BT", _deferred_entry=(_Side.BUY, 1.0),
               cancel_all_orders=lambda i: calls.append(("cancel",)),
               close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
               unsubscribe_bars=lambda b: calls.append(("unsub",)))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsub",)] and stub._deferred_entry is None
