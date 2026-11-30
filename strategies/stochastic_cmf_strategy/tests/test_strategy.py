from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.stochastic_cmf_strategy as strategy_package
from strategies.stochastic_cmf_strategy.strategy import StochasticCmfSignal
from strategies.stochastic_cmf_strategy.strategy import StochasticCmfStrategyConfig


class IndicatorTest(unittest.TestCase):
    def test_stochastic_uses_source_sma_pipeline(self) -> None:
        signal = StochasticCmfSignal(period_k=2, smooth_k=2, period_d=2, cmf_length=1)
        self.assertEqual(signal._update_stochastic(high=10.0, low=0.0, close=5.0), (None, None))
        self.assertEqual(signal._update_stochastic(high=20.0, low=0.0, close=10.0), (None, None))
        self.assertEqual(signal._update_stochastic(high=20.0, low=0.0, close=20.0), (75.0, None))
        self.assertEqual(signal._update_stochastic(high=20.0, low=0.0, close=0.0), (50.0, 62.5))

    def test_cmf_uses_zero_flow_for_zero_range_bar(self) -> None:
        signal = StochasticCmfSignal(period_k=1, smooth_k=1, period_d=1, cmf_length=2)
        self.assertIsNone(signal._update_cmf(high=10.0, low=10.0, close=10.0, volume=5.0))
        self.assertEqual(signal._update_cmf(high=10.0, low=0.0, close=10.0, volume=5.0), 0.5)


class SignalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.signal = StochasticCmfSignal(period_k=1, smooth_k=1, period_d=2, cmf_length=1)

    def test_bullish_cross_enters_long_and_emits_source_short_exit(self) -> None:
        self.signal.update(high=10.0, low=0.0, close=10.0, volume=10.0)
        self.signal.update(high=10.0, low=0.0, close=0.0, volume=10.0)
        decision = self.signal.update(high=10.0, low=0.0, close=10.0, volume=10.0)
        self.assertEqual(decision.enter_side, "LONG")
        self.assertTrue(decision.close_short)
        self.assertFalse(decision.close_long)

    def test_bearish_cross_preserves_positive_source_short_threshold(self) -> None:
        self.signal.update(high=10.0, low=0.0, close=0.0, volume=10.0)
        self.signal.update(high=10.0, low=0.0, close=10.0, volume=10.0)
        decision = self.signal.update(high=100.0, low=0.0, close=53.0, volume=10.0)
        self.assertEqual(decision.enter_side, "SHORT")
        self.assertFalse(decision.close_long)

    def test_historical_warmup_updates_cross_state_without_trading(self) -> None:
        self.signal.update(high=10.0, low=0.0, close=10.0, volume=10.0, trading_enabled=False)
        self.signal.update(high=10.0, low=0.0, close=0.0, volume=10.0, trading_enabled=False)
        decision = self.signal.update(
            high=10.0,
            low=0.0,
            close=10.0,
            volume=10.0,
            trading_enabled=False,
        )
        self.assertIsNone(decision.enter_side)


class ConfigContractTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = StochasticCmfStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            period_k=20,
            smooth_k=1,
            period_d=3,
            cmf_length=10,
        )
        self.assertEqual((config.period_k, config.smooth_k, config.period_d, config.cmf_length), (20, 1, 3, 10))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = document["strategy"]
        config = StochasticCmfStrategyConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.period_k + config.smooth_k + config.period_d - 1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if inspect.isclass(value) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_discovery_resolves_local_package(self) -> None:
        descriptor = resolve_strategy("stochastic_cmf_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, strategy_package.StochasticCmfStrategy)
        self.assertIs(descriptor.config_cls, strategy_package.StochasticCmfStrategyConfig)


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

from strategies.stochastic_cmf_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.StochasticCmfStrategy
_CFG = _module.StochasticCmfStrategyConfig
_SLUG = "stochastic-cmf-strategy"
_SIZER = "_qty"
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{"order_fraction": 1.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"max_total_exposure_fraction": 0.00003}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}]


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
    # Scale the budget so the rounded quantity is well above the 0.01 step.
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
    # Legacy fixed quantity 1 HYPE at the benchmark-window median close 61.133, leverage 10.
    assert strategy.config.order_fraction == _pytest.approx(1.0 * 61.133 / (100000.0 * 10.0), rel=1e-9)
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


def _market_bar(high, low, close, open_=None, volume=1.0, ts_event=0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=ts_event)


def _flat_bar(price):
    return _market_bar(price, price, price)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_BOUND = ("_risk_exit", "_latch_exit", "_stop_hit", "_is_in_position", "_average_entry") + ("_reverse_to", "_try_deferred_entry", "on_position_closed", "on_order_canceled",)


def _stub(*, long=False, short=False, pending=False, signal=0, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_market_bar(1, 1, 1).bar_type,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT,
                      "bar_type": _market_bar(1, 1, 1).bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_signal = lambda bar, trading_enabled: _module.SignalDecision(
        enter_side={1: "LONG", -1: "SHORT"}.get(state["signal"]))
    return stub, calls, state


def _go_flat(state):
    state.update(long=False, short=False, positions=[])


_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_LONG_EDGE = 100.0 * (100.0 - _STOP_PCT) / 100.0
_SHORT_EDGE = 100.0 * (100.0 + _STOP_PCT) / 100.0


def test_v3_signal_enters_from_flat():
    stub, calls, _ = _stub(signal=1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(signal=-1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("enter", _Side.SELL, 100.0)]


def test_v3_no_add_while_in_position_and_pending_blocks_entry():
    stub, calls, _ = _stub(long=True, signal=1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert not _entries(calls)
    stub, calls, _ = _stub(pending=True, signal=1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert not _entries(calls)


def test_v3_long_stop_boundary_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _flat_bar(_LONG_EDGE + 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _flat_bar(_LONG_EDGE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_stop_boundary_closes_reduce_only():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _flat_bar(_SHORT_EDGE - 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _flat_bar(_SHORT_EDGE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_stop_exit_does_not_enter_on_same_bar():
    stub, calls, _ = _stub(long=True, signal=-1, avg_px_open=100.0)
    _CLS.on_bar(stub, _flat_bar(_LONG_EDGE - 0.5))
    assert not _entries(calls)
    assert stub._deferred_entry is None


def test_v3_restart_stop_rebuilt_from_average_entry():
    # No in-memory stop state after restart: the level comes from the cached avg_px_open.
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _flat_bar(2.0 * _LONG_EDGE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=1)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, signal=1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert ("close", _INSTRUMENT, True) in calls
    assert not _entries(calls)
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(None)  # still short: must not open
    assert not _entries(calls)
    _go_flat(state)
    state["pending"] = True
    stub.on_order_canceled(None)
    assert not _entries(calls)
    state["pending"] = False
    stub.on_position_closed(None)
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)
    assert stub._deferred_entry is None


def test_v3_stale_deferred_entry_dropped_on_next_bar():
    stub, calls, state = _stub(short=True, signal=1)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    state["signal"] = 0
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    _go_flat(state)
    stub.on_position_closed(None)
    assert not _entries(calls)


def test_v3_source_close_signal_is_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub._update_signal = lambda bar, trading_enabled: _module.SignalDecision(close_long=True)
    _CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert _orders(calls) == [("close", _INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
