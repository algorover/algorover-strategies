from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.sma_offset_fluctuation.strategy import ConditionalTrailingStop
from strategies.sma_offset_fluctuation.strategy import SmaOffsetFluctuation
from strategies.sma_offset_fluctuation.strategy import SmaOffsetFluctuationConfig
from strategies.sma_offset_fluctuation.strategy import SmaOffsetSignalState


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def source_config(**overrides) -> SmaOffsetFluctuationConfig:
    """Build an explicit configuration containing the representable FMZ defaults."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "fast_period": 14,
        "slow_period": 100,
        "reference_period": 30,
        "low_offset": 0.001,
        "high_offset": 0.0164,
        "order_fraction": 0.96,
        "max_total_exposure_fraction": 1.0,
        "trailing_percent": 1.35,
        "warmup_days": 101,
    }
    values.update(overrides)
    return SmaOffsetFluctuationConfig(**values)


class SignalStateTests(unittest.TestCase):
    def test_entry_preserves_positive_distance_and_opposed_sma_slopes(self) -> None:
        state = SmaOffsetSignalState(
            fast_period=10,
            slow_period=55,
            reference_period=20,
            low_offset=0.001,
            high_offset=0.0164,
        )
        closes = [200.0] + [100.0] * 44 + [float(value) for value in range(90, 100)]
        for close in closes:
            state.update(low=close, close=close, has_open_profit=False)
        signal = state.update(low=80.0, close=110.0, has_open_profit=False)
        self.assertTrue(signal.enter_long)

    def test_rising_three_matches_current_above_each_prior_value(self) -> None:
        state = SmaOffsetSignalState(
            fast_period=10,
            slow_period=55,
            reference_period=20,
            low_offset=0.0,
            high_offset=0.0,
        )
        for close in range(100, 155):
            state.update(low=float(close), close=float(close), has_open_profit=True)
        state.update(low=154.0, close=154.0, has_open_profit=True)
        state.update(low=156.0, close=156.0, has_open_profit=True)
        signal = state.update(low=158.0, close=158.0, has_open_profit=True)
        self.assertTrue(signal.arm_long_exit)


class ConditionalTrailingStopTests(unittest.TestCase):
    def test_stop_is_latent_until_exit_signal_and_then_persists(self) -> None:
        state = ConditionalTrailingStop(10.0)
        self.assertEqual(state.update_candidate(100.0), 90.0)
        self.assertFalse(state.triggered(80.0))
        self.assertEqual(state.update_candidate(120.0), 108.0)
        self.assertEqual(state.arm(), 108.0)
        self.assertTrue(state.triggered(107.0))

    def test_candidate_advances_without_moving_armed_stop(self) -> None:
        state = ConditionalTrailingStop(10.0)
        state.update_candidate(100.0)
        state.arm()
        state.update_candidate(120.0)
        self.assertEqual(state.active_stop, 90.0)
        self.assertEqual(state.arm(), 108.0)


class StrategyContractTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = SmaOffsetFluctuation(source_config())
        self.assertEqual(strategy.config.fast_period, 14)
        self.assertEqual(strategy.config.slow_period, 100)
        self.assertEqual(strategy.config.reference_period, 30)
        self.assertEqual(strategy.config.low_offset, 0.001)
        self.assertEqual(strategy.config.high_offset, 0.0164)
        self.assertEqual(strategy.config.order_fraction, 0.96)
        self.assertEqual(strategy.config.trailing_percent, 1.35)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        strategy = SmaOffsetFluctuation(SmaOffsetFluctuationConfig(**values))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertGreaterEqual(strategy.config.warmup_days, strategy.config.slow_period + 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "sma_offset_fluctuation", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)

    def test_invalid_source_ranges_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SmaOffsetFluctuation(source_config(fast_period=9))
        with self.assertRaises(ValueError):
            SmaOffsetFluctuation(source_config(low_offset=-0.001))
        with self.assertRaises(ValueError):
            SmaOffsetFluctuation(source_config(warmup_days=100))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sma_offset_fluctuation import strategy as _module  # noqa: E402
from strategies.sma_offset_fluctuation.strategy import SmaOffsetSignal  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SmaOffsetFluctuation
_CFG = _module.SmaOffsetFluctuationConfig
_SLUG = "sma-offset-fluctuation"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.96
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'max_total_exposure_fraction': 0.5}, {'order_fraction': 1.5, 'max_total_exposure_fraction': 1.0}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


# --- V3 behaviour: loss exit latch and restart ---------------------------------------


def _stub(*, long=False, avg=100.0, record=True, pending=False, signal=SmaOffsetSignal(False, False), **attrs):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, **attrs,
    )
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    stub._signal = signal
    stub.signals = _NS(update=lambda **kw: stub._signal)
    stub.trailing_stop = _module.ConditionalTrailingStop(1.0)
    stub._has_open_profit = lambda close: False
    stub._enter_long = lambda price: calls.append(("enter", _Side.BUY))
    for name in ('on_bar', '_latch_exit', '_stop_hit', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


_LONG = SmaOffsetSignal(True, False)
_NONE = SmaOffsetSignal(False, False)


def test_v3_flat_signal_enters():
    stub, calls, _ = _stub(signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("enter", _Side.BUY)]


def test_v3_stop_loss_from_actual_fill_latches_reduce_only_close():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, state = _stub(long=True, avg=100.0)
    stub.on_bar(_market_bar(low=100.0 - pct + 0.01, high=101.0, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "enter")]
    calls.clear()
    stub._signal = _LONG
    stub.on_bar(_market_bar(low=100.0 - pct, high=101.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_market_bar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    stub.on_bar(_market_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_rebuilds_stop_from_avg_px_open():
    pct = _preset()["strategy"]["stop_loss_pct"]
    level = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub.on_bar(_market_bar(low=level + 0.5, high=201.0, close=199.0))
    assert not [c for c in calls if c[0] == "cancel"]
    stub.on_bar(_market_bar(low=level, high=201.0, close=199.0))
    assert ("cancel",) in calls and calls[-1] == ("close", True)


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == []


def test_v3_armed_trailing_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, avg=100.0)
    stub.trailing_stop.update_candidate(110.0)
    stub.trailing_stop.arm()
    stub.on_bar(_market_bar(low=108.9, high=111.0, close=109.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
