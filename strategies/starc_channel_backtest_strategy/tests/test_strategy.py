import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.starc_channel_backtest_strategy import StarcChannelBacktestStrategy
from strategies.starc_channel_backtest_strategy import StarcChannelBacktestStrategyConfig
from strategies.starc_channel_backtest_strategy.strategy import RollingSma, starc_signal


class SignalTests(unittest.TestCase):
    def test_signal_breaks_out_and_persists_inside_channel(self):
        self.assertEqual(starc_signal(111.0, 110.0, 90.0, 0, False), 1)
        self.assertEqual(starc_signal(100.0, 110.0, 90.0, 1, False), 1)
        self.assertEqual(starc_signal(89.0, 110.0, 90.0, 1, False), -1)

    def test_reverse_flips_source_direction(self):
        self.assertEqual(starc_signal(111.0, 110.0, 90.0, 0, True), -1)
        self.assertEqual(starc_signal(89.0, 110.0, 90.0, 0, True), 1)

    def test_sma_uses_exact_rolling_window(self):
        sma = RollingSma(3)
        for value in (1.0, 2.0, 3.0):
            sma.update(value)
        self.assertTrue(sma.initialized)
        self.assertEqual(sma.value, 2.0)
        sma.update(6.0)
        self.assertEqual(sma.value, 11.0 / 3.0)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = StarcChannelBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            ma_length=5,
            atr_length=15,
            multiplier=1.33,
            reverse=False,
        )
        strategy = StarcChannelBacktestStrategy(config)
        self.assertEqual(strategy.config.ma_length, 5)
        self.assertEqual(strategy.config.atr_length, 15)
        self.assertEqual(strategy.config.multiplier, 1.33)
        self.assertFalse(strategy.config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = StarcChannelBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ma_length=strategy_data["ma_length"],
            atr_length=strategy_data["atr_length"],
            multiplier=strategy_data["multiplier"],
            reverse=strategy_data["reverse"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.atr_length)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.starc_channel_backtest_strategy import strategy as _module
from strategies.starc_channel_backtest_strategy.strategy import StarcChannelBacktestStrategy as _Strategy
from strategies.starc_channel_backtest_strategy.strategy import StarcChannelBacktestStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "starc-channel-backtest-strategy"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping (see the order_fraction description in the manifest).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.018602)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.1, low=99.9, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg,
        instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_ENTRY = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_BOUND = ('on_bar', '_stop_hit', '_latch_exit', '_has_pending', '_is_flat', '_entry_price', 'on_position_closed')


def _stub(signal=_NONE, **kw):
    stub, calls, state = _base_stub(_BOUND, **kw)
    stub.signal = signal
    stub._signals = lambda *a, **k: stub.signal
    stub.config.stop_loss_pct = 2.0
    return stub, calls, state


def test_flat_signal_enters():
    stub, calls, _ = _stub(_ENTRY)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(_ENTRY, long=True)
    stub.on_bar(_vbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(_ENTRY, pending=True)
    stub.on_bar(_vbar())
    assert not _entries(calls)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(_NONE, long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_long_risk_exit_0_from_actual_fill_latches_reduce_only_close():
    # Levels derive from the cached position's avg_px_open, so they survive a restart.
    stub, calls, state = _stub(_NONE, long=True, avg=100.0)
    stub.on_bar(_vbar(**{'low': 98.01}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'low': 98.0}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_long_risk_exit_1_from_actual_fill_latches_reduce_only_close():
    # Levels derive from the cached position's avg_px_open, so they survive a restart.
    stub, calls, state = _stub(_NONE, long=True, avg=200.0)
    stub.on_bar(_vbar(**{'low': 196.01, 'high': 200.5, 'close': 200.0}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'low': 196.0, 'high': 200.5, 'close': 200.0}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_risk_exit_2_from_actual_fill_latches_reduce_only_close():
    # Levels derive from the cached position's avg_px_open, so they survive a restart.
    stub, calls, state = _stub(_NONE, short=True, avg=100.0)
    stub.on_bar(_vbar(**{'high': 101.99}))
    assert calls == []
    stub.signal = _ENTRY
    stub.on_bar(_vbar(**{'high': 102.0}))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(_ENTRY, short=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[], pending=True)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # flat but pending -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["pending"] = False
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_reversal_to_short_closes_long_first():
    stub, calls, _ = _stub({"long": False, "short": True, "exit_long": False, "exit_short": False}, long=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL


def test_flat_short_signal_enters_short():
    stub, calls, _ = _stub({"long": False, "short": True, "exit_long": False, "exit_short": False})
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]

if __name__ == "__main__":
    unittest.main()
