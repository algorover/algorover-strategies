import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_dual_ma_hourly_trend import (
    RsiDualMaHourlyTrend,
    RsiDualMaHourlyTrendConfig,
)
from strategies.rsi_dual_ma_hourly_trend.strategy import _SignalState


class StrategyTests(unittest.TestCase):
    def _source_config(self, **overrides) -> RsiDualMaHourlyTrendConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            "rsi_length": 14,
            "rsi_level": 50.0,
            "fast_ma_length": 10,
            "slow_ma_length": 21,
            "atr_length": 14,
            "atr_multiplier": 1.5,
            "risk_reward_multiplier": 2.0,
            "warmup_days": 2,
        }
        values.update(overrides)
        return RsiDualMaHourlyTrendConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        config = self._source_config()
        strategy = RsiDualMaHourlyTrend(config)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_level, 50.0)
        self.assertEqual(config.fast_ma_length, 10)
        self.assertEqual(config.slow_ma_length, 21)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 1.5)
        self.assertEqual(config.risk_reward_multiplier, 2.0)
        self.assertIsInstance(strategy, RsiDualMaHourlyTrend)

    def test_signal_state_emits_source_direction_on_crosses(self):
        config = self._source_config(
            rsi_length=2,
            fast_ma_length=2,
            slow_ma_length=3,
            atr_length=2,
        )
        long_state = _SignalState(config)
        long_results = [
            long_state.update(high=value + 1, low=value - 1, close=value)
            for value in [30.0, 30.0, 30.0, 0.0, 16.0, 15.0]
        ]
        self.assertTrue(long_results[-1][0])
        self.assertFalse(long_results[-1][1])

        short_state = _SignalState(config)
        short_results = [
            short_state.update(high=value + 1, low=value - 1, close=value)
            for value in [0.0, 0.0, 0.0, 30.0, 14.0, 15.0]
        ]
        self.assertFalse(short_results[-1][0])
        self.assertTrue(short_results[-1][1])

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = RsiDualMaHourlyTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 24, config.slow_ma_length)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_dual_ma_hourly_trend import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiDualMaHourlyTrend
_CFG = _module.RsiDualMaHourlyTrendConfig
_SLUG = "rsi-dual-ma-hourly-trend"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = []
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}]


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


from nautilus_trader.model.enums import OrderSide as _Side, OrderType as _OrderType  # noqa: E402


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.rsi_dual_ma_hourly_trend.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

_STOP_LEG = _NS(is_reduce_only=True, order_type=_OrderType.STOP_MARKET)
_TP_LEG = _NS(is_reduce_only=True, order_type=_OrderType.LIMIT)


def _stub(*, side=0, orders=(), inflight=(), signal=(False, False, 2.0)):
    calls = []
    state = {"side": side, "orders": list(orders), "inflight": list(inflight)}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type=cfg.bar_type,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: list(state["orders"]),
                  orders_inflight=lambda **kw: list(state["inflight"])),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        cancel_order=lambda o: calls.append(("cancel_order", o)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_protection_guard", "_latch_exit", "_reverse_or_enter", "_has_pending_orders"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda bar, trade: signal
    stub._enter_bracket = lambda s, close, atr: calls.append(("enter", s, close, atr))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_signal_opens_bracket_through_sizing_path():
    stub, calls, _ = _stub(signal=(True, False, 2.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _Side.BUY, 100.0, 2.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=1, orders=[_STOP_LEG, _TP_LEG], signal=(False, True, 2.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0, 2.0)
    _CLS.on_position_closed(stub, None)  # still long: the deferred entry is dropped
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.SELL, 100.0, 2.0)
    state["side"], state["orders"] = 0, []
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", _Side.SELL, 100.0, 2.0)


def test_v3_protected_position_keeps_bracket_and_same_side_signal_is_ignored():
    stub, calls, _ = _stub(side=1, orders=[_STOP_LEG, _TP_LEG], signal=(True, False, 2.0))
    _CLS.on_bar(stub, _market_bar())
    assert calls == []


def test_v3_restart_position_without_stop_is_closed_by_latch():
    stub, calls, state = _stub(side=-1, orders=[_TP_LEG], signal=(False, True, 2.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    state["side"], state["orders"] = 0, [_TP_LEG]
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    stub._advance = lambda bar, trade: (True, False, 2.0)
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0, 2.0)


def test_v3_flat_orphan_reduce_only_legs_are_cancelled():
    stub, calls, _ = _stub(orders=[_TP_LEG])
    _CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel_order", _TP_LEG)]


def test_v3_bracket_legs_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.identifiers import StrategyId, TraderId
    from nautilus_trader.test_kit.providers import TestInstrumentProvider

    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    factory = OrderFactory(trader_id=TraderId("T-001"), strategy_id=StrategyId("S-001"),
                           clock=TestClock())
    submitted = []
    stub = _NS(instrument=instrument, config=_config(instrument_id=str(instrument.id)),
               order_factory=factory, submit_order_list=submitted.append)
    stub._quantity = lambda price: instrument.make_qty(0.01)
    _CLS._enter_bracket(stub, _Side.BUY, 50000.0, 200.0)
    entry, *legs = submitted[0].orders
    assert not entry.is_reduce_only and len(legs) == 2
    assert all(leg.is_reduce_only for leg in legs)


if __name__ == "__main__":
    unittest.main()
