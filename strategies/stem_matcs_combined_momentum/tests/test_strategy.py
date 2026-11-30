import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.stem_matcs_combined_momentum import (
    StemMatcsCombinedMomentum,
    StemMatcsCombinedMomentumConfig,
)
from strategies.stem_matcs_combined_momentum.strategy import _PineAtr, _SignalState


class StemMatcsCombinedMomentumTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = StemMatcsCombinedMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        strategy = StemMatcsCombinedMomentum(config)

        self.assertEqual(strategy.config.st_ema_period, 1)
        self.assertEqual(strategy.config.atr_period, 95)
        self.assertEqual(strategy.config.atr_multiplier, 2.1)
        self.assertEqual(strategy.config.fast_period, 3)
        self.assertEqual(strategy.config.medium_period, 9)
        self.assertEqual(strategy.config.slow_period, 12)
        self.assertEqual(strategy.config.signal_period, 16)
        self.assertEqual(strategy.config.volume_threshold, 200.0)
        self.assertEqual(strategy.config.initial_short_stop_offset, 0.0)
        self.assertEqual(strategy.config.initial_long_stop_offset, 0.0)
        self.assertEqual(strategy.config.long_stop_adjustment, 0.0)
        self.assertEqual(strategy.config.short_stop_adjustment, 0.0)

    def test_pine_atr_uses_sma_seed_then_wilder_updates(self):
        atr = _PineAtr(period=3)

        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertEqual(atr.update(12.0, 8.0, 9.0), 3.0)
        self.assertAlmostEqual(atr.update(11.0, 8.0, 10.0), 3.0)

    def test_long_signal_requires_volume_and_rising_fsignal(self):
        state = _SignalState(
            st_ema_period=1,
            atr_period=1,
            atr_multiplier=1.0,
            fast_period=1,
            medium_period=2,
            slow_period=3,
            signal_period=2,
            volume_threshold=200.0,
        )

        state.update(11.0, 9.0, 10.0, 500.0)
        state.update(7.0, 5.0, 6.0, 500.0)
        state.update(4.0, 2.0, 3.0, 500.0)
        low_volume = state.update(13.0, 11.0, 12.0, 200.0)

        self.assertFalse(low_volume[0])

    def test_short_signal_requires_four_previous_long_directions(self):
        state = _SignalState(
            st_ema_period=1,
            atr_period=1,
            atr_multiplier=0.1,
            fast_period=1,
            medium_period=2,
            slow_period=3,
            signal_period=2,
            volume_threshold=200.0,
        )
        for close in (10.0, 11.0, 12.0, 13.0, 14.0):
            state.update(close + 1.0, close - 1.0, close, 0.0)
        signal = state.update(5.0, 3.0, 4.0, 0.0)

        self.assertTrue(signal[1])

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = StemMatcsCombinedMomentumConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(strategy_config.warmup_days * 24, strategy_config.atr_period)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "stem_matcs_combined_momentum",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, StemMatcsCombinedMomentumConfig)
        self.assertIs(descriptor.strategy_cls, StemMatcsCombinedMomentum)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.stem_matcs_combined_momentum import strategy as _module
from strategies.stem_matcs_combined_momentum.strategy import StemMatcsCombinedMomentum as _Strategy
from strategies.stem_matcs_combined_momentum.strategy import StemMatcsCombinedMomentumConfig as _Config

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
    assert event["strategy_slug"] == "stem-matcs-combined-momentum"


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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'initial_long_stop_offset': -1.0}])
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('atr_multiplier',):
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


_BOUND = ('on_bar', '_has_inflight', '_reverse_or_enter', '_open', 'on_position_closed', '_replace_trailing_stop',
          '_has_resting_stop', '_latch_exit', '_has_pending', '_is_flat')


def _stub(sig=(False, False), *, stop=95.0, resting=False, **kw):
    stub, calls, st = _base_stub(_BOUND, **kw)
    st["resting"] = resting
    stub.cache.orders_open = lambda **k: ([_NS(is_reduce_only=True)] if st["resting"] else []) + (
        [_NS(is_reduce_only=False)] if st["pending"] else [])
    stub.sig = sig
    stub._update = lambda bar: stub.sig
    stub._latest_long_stop = stub._latest_short_stop = stop
    stub._pending_initial_stop = None
    stub._submit_stop = lambda side, qty, price: (calls.append(("stop", side, price)), True)[1]
    return stub, calls, st


def test_flat_signal_enters_with_initial_stop_at_close():
    stub, calls, _ = _stub((True, False))
    stub.on_bar(_vbar(close=100.0))
    assert calls == [("enter", _Side.BUY)] and stub._pending_initial_stop == 100.0


def test_rejected_sizing_clears_initial_stop():
    stub, calls, _ = _stub((False, True))
    stub._enter = lambda side, *a: False
    stub.on_bar(_vbar())
    assert stub._pending_initial_stop is None


def test_open_position_replaces_trailing_stop_reduce_only_path():
    stub, calls, _ = _stub((True, False), long=True)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("stop", _Side.SELL, 95.0)]


def test_inflight_order_blocks_entry():
    stub, calls, _ = _stub((True, False))
    stub.cache.orders_inflight = lambda **k: [1]
    stub.on_bar(_vbar())
    assert calls == []


def test_restart_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_without_stop_keeps_resting_stop_else_closes():
    stub, calls, _ = _stub(long=True, stop=None, resting=True)
    stub.on_bar(_vbar())
    assert calls == []
    stub, calls, state = _stub(long=True, stop=None)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.sig = (True, False)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub((False, True), long=True)
    stub.on_bar(_vbar(close=100.0))
    assert calls[-2:] == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0, 100.0)
    deferred = stub._deferred_entry
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still long -> no entry
    assert not _entries(calls)
    stub._deferred_entry = deferred
    state.update(long=False, positions=[], pending=True)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls)
    stub._deferred_entry = deferred
    state["pending"] = False
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.SELL) and stub._pending_initial_stop == 100.0

if __name__ == "__main__":
    unittest.main()
