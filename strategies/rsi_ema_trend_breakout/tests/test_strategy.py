import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ema_trend_breakout import RsiEmaTrendBreakout
from strategies.rsi_ema_trend_breakout import RsiEmaTrendBreakoutConfig
from strategies.rsi_ema_trend_breakout.strategy import WilderRsi
from strategies.rsi_ema_trend_breakout.strategy import entry_signal
from strategies.rsi_ema_trend_breakout.strategy import exit_signal


class RsiEmaTrendBreakoutTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        package = __import__("strategies.rsi_ema_trend_breakout", fromlist=["__all__"])
        self.assertEqual(
            set(package.__all__),
            {"RsiEmaTrendBreakout", "RsiEmaTrendBreakoutConfig"},
        )
        self.assertTrue(issubclass(RsiEmaTrendBreakoutConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiEmaTrendBreakout, Strategy))

    def test_source_defaults_with_explicit_config(self) -> None:
        config = RsiEmaTrendBreakoutConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.fast_ema_period, 9)
        self.assertEqual(config.medium_ema_period, 21)
        self.assertEqual(config.slow_ema_period, 55)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.rsi_midpoint, 50.0)
        self.assertEqual(config.order_fraction, 0.075065)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = RsiEmaTrendBreakoutConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.medium_ema_period)
        self.assertLess(config.medium_ema_period, config.slow_ema_period)
        self.assertLess(config.rsi_oversold, config.rsi_midpoint)
        self.assertLess(config.rsi_midpoint, config.rsi_overbought)

    def test_entry_direction_and_filters_match_source(self) -> None:
        self.assertEqual(entry_signal(99.0, 102.0, 100.0, 101.0, 98.0, 103.0), OrderSide.BUY)
        self.assertEqual(entry_signal(101.0, 98.0, 100.0, 99.0, 102.0, 97.0), OrderSide.SELL)
        self.assertIsNone(entry_signal(99.0, 102.0, 100.0, 101.0, 102.5, 103.0))
        self.assertIsNone(entry_signal(101.0, 98.0, 100.0, 99.0, 97.5, 97.0))

    def test_rsi_exit_crosses_preserve_position_direction(self) -> None:
        self.assertTrue(exit_signal(OrderSide.BUY, 72.0, 69.0, 70.0, 30.0, 50.0))
        self.assertFalse(exit_signal(OrderSide.BUY, 72.0, 49.0, 70.0, 30.0, 50.0))
        self.assertTrue(exit_signal(OrderSide.SELL, 28.0, 31.0, 70.0, 30.0, 50.0))
        self.assertFalse(exit_signal(OrderSide.SELL, 28.0, 51.0, 70.0, 30.0, 50.0))
        self.assertFalse(exit_signal(None, 72.0, 69.0, 70.0, 30.0, 50.0))

    def test_wilder_rsi_initializes_after_source_period(self) -> None:
        rsi = WilderRsi(3)
        for close in (10.0, 11.0, 12.0):
            rsi.update(close)
        self.assertFalse(rsi.initialized)
        rsi.update(13.0)
        self.assertTrue(rsi.initialized)
        self.assertEqual(rsi.value, 100.0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "rsi_ema_trend_breakout", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiEmaTrendBreakout)
        self.assertIs(descriptor.config_cls, RsiEmaTrendBreakoutConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_ema_trend_breakout import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiEmaTrendBreakout
_CFG = _module.RsiEmaTrendBreakoutConfig
_SLUG = "rsi-ema-trend-breakout"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.075065
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{'order_fraction': 0.1}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}]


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


from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402


def _stub(*, side=0, pending=False, avg=100.0, ready=True):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg,
        previous_fast=1.0, previous_medium=1.0, previous_rsi=50.0,
        fast_ema=_NS(value=1.0), medium_ema=_NS(value=1.0), slow_ema=_NS(value=1.0),
        rsi=_NS(value=50.0),
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_risk_guard", "_latch_exit", "_reverse_to", "_has_pending_orders"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_indicators = lambda bar: None
    stub._indicators_initialized = lambda: ready
    stub._submit_entry = lambda s, price: calls.append(("enter", s, price))
    return stub, calls, state


def _run(stub, bar, *, entry=None, exit_=False):
    with _patch.object(_module, "entry_signal", return_value=entry), \
            _patch.object(_module, "exit_signal", return_value=exit_):
        _CLS.on_bar(stub, bar)


_IID = _config().instrument_id


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub()
    _run(stub, _market_bar(), entry=_Side.BUY)
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=1)
    _run(stub, _market_bar(), entry=_Side.SELL)
    assert _orders(calls) == [("close", _IID, True)]
    assert stub._pending_reversal == (_Side.SELL, 100.0)
    _CLS.on_position_closed(stub, None)  # still long
    assert not [c for c in calls if c[0] == "enter"]
    stub._pending_reversal = (_Side.SELL, 100.0)
    state["side"] = 0
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", _Side.SELL, 100.0)


def test_v3_rsi_exit_closes_reduce_only_without_entry():
    stub, calls, _ = _stub(side=-1)
    _run(stub, _market_bar(), entry=_Side.BUY, exit_=True)
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal is None


def test_v3_percent_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(side=1)
    _run(stub, _market_bar(low=92.01))
    assert _orders(calls) == [] and stub._exit_pending is False
    stub2, calls2, _ = _stub(side=1)
    _run(stub2, _market_bar(low=92.0), entry=_Side.SELL)
    assert calls2 == [("cancel", _IID), ("close", _IID, True)] and stub2._exit_pending is True
    stub3, calls3, _ = _stub(side=-1)
    _run(stub3, _market_bar(high=108.0))
    assert _orders(calls3) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0, ready=False)
    _run(stub, _market_bar(low=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=-1, avg=None, ready=False)
    _run(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar(), entry=_Side.BUY)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _market_bar(), entry=_Side.BUY)
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_shutdown_closes_reduce_only():
    calls = []
    stub = _NS(config=_config(), _pending_reversal=(_Side.BUY, 1.0),
               cancel_all_orders=lambda i: calls.append(("cancel", i)),
               close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
               unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)))
    _CLS.on_stop(stub)
    assert calls[:2] == [("cancel", _IID), ("close", _IID, True)] and stub._pending_reversal is None

if __name__ == "__main__":
    unittest.main()
