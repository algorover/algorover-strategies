import json
import unittest
from pathlib import Path

import strategies.rsi_dynamic_divergence_quantitative_strategy as strategy_package
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType
from nautilus_trader.trading.strategy import Strategy

from strategies.rsi_dynamic_divergence_quantitative_strategy import (
    RsiDynamicDivergenceQuantitativeStrategy,
)
from strategies.rsi_dynamic_divergence_quantitative_strategy import (
    RsiDynamicDivergenceQuantitativeStrategyConfig,
)
from strategies.rsi_dynamic_divergence_quantitative_strategy.strategy import (
    RsiPivotDivergenceTracker,
)
from strategies.rsi_dynamic_divergence_quantitative_strategy.strategy import WilderRsi
from strategies.rsi_dynamic_divergence_quantitative_strategy.strategy import (
    calculate_exit_prices,
)


class RsiDynamicDivergenceQuantitativeStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "RsiDynamicDivergenceQuantitativeStrategy",
                "RsiDynamicDivergenceQuantitativeStrategyConfig",
            ],
        )
        self.assertTrue(
            issubclass(RsiDynamicDivergenceQuantitativeStrategyConfig, StrategyConfig)
        )
        self.assertTrue(issubclass(RsiDynamicDivergenceQuantitativeStrategy, Strategy))

    def test_source_defaults_through_explicit_config(self) -> None:
        config = RsiDynamicDivergenceQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.look_left, 5)
        self.assertEqual(config.look_right, 5)
        self.assertEqual(config.range_lower, 5)
        self.assertEqual(config.range_upper, 60)
        self.assertEqual(config.sl_tp_method, "Swing")
        self.assertEqual(config.swing_lookback, 20)
        self.assertEqual(config.swing_margin_pct, 1.0)
        self.assertEqual(config.rr_swing, 2.0)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 1.5)
        self.assertEqual(config.rr_atr, 2.0)
        self.assertEqual(config.order_fraction, 0.1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = RsiDynamicDivergenceQuantitativeStrategyConfig(
            **strategy,
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLessEqual(config.range_lower, config.range_upper)
        self.assertIn(config.sl_tp_method, {"Swing", "ATR"})

    def test_wilder_rsi_matches_flat_and_rising_edge_cases(self) -> None:
        flat = WilderRsi(3)
        self.assertEqual([flat.update(10.0) for _ in range(4)][-1], 100.0)
        rising = WilderRsi(3)
        values = [rising.update(value) for value in [1.0, 2.0, 3.0, 4.0]]
        self.assertEqual(values, [None, None, None, 100.0])

    def test_bullish_and_bearish_divergence_preserve_direction(self) -> None:
        bullish = RsiPivotDivergenceTracker(1, 1, 1, 10)
        bullish_inputs = [
            (50.0, 10.0, 12.0),
            (30.0, 9.0, 11.0),
            (45.0, 10.0, 12.0),
            (55.0, 9.5, 13.0),
            (35.0, 8.0, 10.0),
            (50.0, 9.0, 11.0),
        ]
        bullish_signals = [bullish.update(*item) for item in bullish_inputs]
        self.assertTrue(bullish_signals[-1].bullish)
        self.assertFalse(bullish_signals[-1].bearish)

        bearish = RsiPivotDivergenceTracker(1, 1, 1, 10)
        bearish_inputs = [
            (40.0, 8.0, 10.0),
            (70.0, 9.0, 11.0),
            (50.0, 8.0, 10.0),
            (35.0, 7.0, 9.0),
            (60.0, 9.0, 12.0),
            (45.0, 8.0, 10.0),
        ]
        bearish_signals = [bearish.update(*item) for item in bearish_inputs]
        self.assertTrue(bearish_signals[-1].bearish)
        self.assertFalse(bearish_signals[-1].bullish)

    def test_swing_and_atr_exit_prices_match_source_formulas(self) -> None:
        long_stop, long_target = calculate_exit_prices(
            OrderSide.BUY, 100.0, "Swing", 90.0, 110.0, 1.0, 2.0, 5.0, 1.5, 2.0
        )
        self.assertAlmostEqual(long_stop, 89.1)
        self.assertAlmostEqual(long_target, 121.8)
        self.assertEqual(
            calculate_exit_prices(
                OrderSide.SELL, 100.0, "ATR", 90.0, 110.0, 1.0, 2.0, 5.0, 1.5, 2.0
            ),
            (107.5, 85.0),
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_dynamic_divergence_quantitative_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiDynamicDivergenceQuantitativeStrategy
_CFG = _module.RsiDynamicDivergenceQuantitativeStrategyConfig
_SLUG = "rsi-dynamic-divergence-quantitative-strategy"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.1
_STOP_PARAMS = ["stop_loss_pct", "atr_multiplier"]
_INVALID = [{'order_fraction': 0.2}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'atr_multiplier': 0.001}, {'swing_margin_pct': -1.0}]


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


def _stub(*, side=0, pending=False, avg=100.0, bullish=False, bearish=False):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=None, entry_price=0.0, active_stop=0.0,
        active_target=0.0, entry_order_ids=set(),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_risk_guard", "_latch_exit", "_reverse_or_enter", "_has_pending_orders",
                 "_check_completed_bar_exits"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_indicators = lambda bar: _module.DivergenceSignal(bullish, bearish)
    stub._update_exit_levels = lambda: None
    stub._submit_entry = lambda s, price: calls.append(("enter", s, price))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(bearish=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _Side.SELL, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=-1, bullish=True)
    _CLS.on_bar(stub, _market_bar(high=100.5))
    assert _orders(calls) == [("close", _IID, True)]
    assert stub._pending_reversal == (_Side.BUY, 100.0)
    stub._pending_reversal = (_Side.BUY, 100.0)
    _CLS.on_position_closed(stub, None)  # still short
    assert not [c for c in calls if c[0] == "enter"]
    stub._pending_reversal = (_Side.BUY, 100.0)
    state["side"] = 0
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _stub(side=1, bearish=True)
    stub._reverse_or_enter = lambda s, price: calls.append(("signal", s))
    _CLS.on_bar(stub, _market_bar(low=92.01))
    assert _orders(calls) == [] and ("signal", _Side.SELL) in calls
    calls.clear()
    _CLS.on_bar(stub, _market_bar(low=92.0))
    assert calls == [("cancel", _IID), ("close", _IID, True)] and stub._exit_pending is True
    stub, calls, _ = _stub(side=-1)
    _CLS.on_bar(stub, _market_bar(high=108.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0)
    assert stub.entry_price == 0.0 and stub.active_stop == 0.0
    _CLS.on_bar(stub, _market_bar(low=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=None)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, bullish=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_shutdown_closes_reduce_only():
    calls = []
    cfg = _config()
    stub = _NS(config=cfg, _pending_reversal=(_Side.BUY, 1.0),
               cancel_all_orders=lambda i: calls.append(("cancel", i)),
               close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
               unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)))
    _CLS.on_stop(stub)
    assert calls[:2] == [("cancel", _IID), ("close", _IID, True)] and stub._pending_reversal is None

if __name__ == "__main__":
    unittest.main()
