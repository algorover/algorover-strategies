from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.multi_step_atr_dynamic_profit_taking as package
from strategies.multi_step_atr_dynamic_profit_taking.strategy import (
    AdaptiveAtrSignalState,
)
from strategies.multi_step_atr_dynamic_profit_taking.strategy import (
    MultiStepAtrDynamicProfitTaking,
)
from strategies.multi_step_atr_dynamic_profit_taking.strategy import (
    MultiStepAtrDynamicProfitTakingConfig,
)
from strategies.multi_step_atr_dynamic_profit_taking.strategy import take_profit_prices
from strategies.multi_step_atr_dynamic_profit_taking.strategy import trend_direction


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class MultiStepAtrDynamicProfitTakingTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self):
        config = MultiStepAtrDynamicProfitTakingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.short_period, 3)
        self.assertEqual(config.long_period, 7)
        self.assertEqual(config.momentum_period, 7)
        self.assertEqual(config.atr_sma_period, 7)
        self.assertEqual(config.trend_strength_threshold, 1.618)
        self.assertEqual(config.atr_length_tp, 14)
        self.assertEqual(
            (
                config.atr_multiplier_tp1,
                config.atr_multiplier_tp2,
                config.atr_multiplier_tp3,
                config.atr_multiplier_tp4,
            ),
            (2.618, 5.0, 10.0, 13.82),
        )
        self.assertEqual(
            (config.tp_level_percent1, config.tp_level_percent2, config.tp_level_percent3),
            (3.0, 8.0, 17.0),
        )
        self.assertEqual((config.tp_percent_atr, config.tp_percent_fixed), (10.0, 10.0))
        self.assertEqual(config.order_fraction, 0.1)
        self.assertTrue(config.use_multi_step_tp)

    def test_take_profit_prices_preserve_long_and_short_direction(self):
        parameters = {
            "entry_price": 100.0,
            "atr": 2.0,
            "atr_multipliers": (2.618, 5.0, 10.0, 13.82),
            "fixed_percentages": (3.0, 8.0, 17.0),
        }

        self.assertEqual(
            take_profit_prices(is_long=True, **parameters),
            (105.236, 110.0, 120.0, 127.64, 103.0, 108.0, 117.0),
        )
        self.assertEqual(
            take_profit_prices(is_long=False, **parameters),
            (94.764, 90.0, 80.0, 72.36, 97.0, 92.0, 83.0),
        )

    def test_trend_direction_uses_symmetric_source_threshold(self):
        self.assertEqual(
            trend_direction(short_ma=11.0, long_ma=10.0, trend_strength=1.7, threshold=1.618),
            1,
        )
        self.assertEqual(
            trend_direction(short_ma=9.0, long_ma=10.0, trend_strength=-1.7, threshold=1.618),
            -1,
        )
        self.assertEqual(
            trend_direction(short_ma=11.0, long_ma=10.0, trend_strength=1.6, threshold=1.618),
            0,
        )

    def test_signal_state_needs_complete_nested_warmup(self):
        state = AdaptiveAtrSignalState(
            short_period=3,
            long_period=7,
            momentum_period=7,
            atr_sma_period=7,
            atr_length_tp=14,
            trend_strength_threshold=1.618,
        )

        signals = [
            state.update(high=101.0 + index, low=99.0 - index * 0.1, close=100.0 + index)
            for index in range(14)
        ]

        self.assertTrue(all(signal.direction == 0 for signal in signals[:-1]))
        self.assertIsNotNone(signals[-1].take_profit_atr)

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_values = preset["strategy"]
        config = MultiStepAtrDynamicProfitTakingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertFalse(preset["backtest"]["download"])

    def test_marketplace_version_and_local_discovery(self):
        marketplace = json.loads((PACKAGE_DIR / "marketplace.json").read_text())
        resolved = resolve_strategy(
            "multi_step_atr_dynamic_profit_taking", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertEqual(marketplace["slug"], "multi-step-atr-dynamic-profit-taking")
        self.assertIs(resolved.strategy_cls, MultiStepAtrDynamicProfitTaking)
        self.assertIs(resolved.config_cls, MultiStepAtrDynamicProfitTakingConfig)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [MultiStepAtrDynamicProfitTakingConfig])
        self.assertEqual(strategies, [MultiStepAtrDynamicProfitTaking])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.multi_step_atr_dynamic_profit_taking import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MultiStepAtrDynamicProfitTaking
CONFIG_CLS = strategy_module.MultiStepAtrDynamicProfitTakingConfig
SIZE_METHOD = "_qty"
SLUG = "multi-step-atr-dynamic-profit-taking"
LEGACY_NOTIONAL = 0.1
INVALID = [{"order_fraction": 0.2, "max_total_exposure_fraction": 0.12},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}]
STOP_PARAMS = ["stop_loss_pct"]
SIGNAL_ATTR = "_update_signal"
_Sig = strategy_module.AdaptiveAtrSignal
LONG_SIG = _Sig(1, True, None)
SHORT_SIG = None  # reversal cancels take-profits first; covered by package-specific tests
NONE_SIG = _Sig(0, False, None)
STOP_CFG = {"stop_loss_pct": 5.0, "use_multi_step_tp": False}
STOP_PCT = 5.0
EXTRA_BOUND = ["_sync_take_profit_orders"]
EXTRA_STUB = {"_take_profit_orders": [], "_filled_take_profit_levels": set(), "_latest_tp_atr": None}


def test_flat_short_signal_enters_directly():
    stub, calls, _ = _bar_stub(signal=_Sig(-1, True, None))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_cancels_take_profits_closes_first_and_opens_only_when_flat():
    stub, calls, st = _bar_stub(long=True, signal=_Sig(-1, True, None))
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    _closed(stub)  # still exposed: no entry
    assert not _entries(calls)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["positions"], st["long"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0) and stub._deferred_entry is None


def test_short_percent_stop_latches_without_entry():
    upper = 100.0 * (100.0 + STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(short=True, signal=_Sig(-1, True, None), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
    assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_take_profit_orders_are_reduce_only():
    submitted = []
    position = SimpleNamespace(is_long=True, avg_px_open=100.0,
                               quantity=SimpleNamespace(as_double=lambda: 10.0))
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", tp_percent_atr=10.0,
                               tp_percent_fixed=10.0),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw, make_price=lambda p: p),
        order_factory=SimpleNamespace(limit=lambda **kw: SimpleNamespace(**kw)),
        submit_order=submitted.append, _take_profit_orders=[], _filled_take_profit_levels=set(),
    )
    Strategy._create_take_profit_orders(stub, position, (101.0,) * 7)
    assert len(submitted) == 7 and all(order.reduce_only for order in submitted)
    assert sum(order.quantity for order in submitted) == pytest.approx(7.0)

# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds





# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires LONG_SIG / SHORT_SIG / NONE_SIG (values returned by the stubbed signal method
# SIGNAL_ATTR), STOP_CFG (config attributes used by the risk exit) and STOP_PCT.

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_stage"] + EXTRA_BOUND


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, ts_event=10**19,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, short=False, pending=False, signal=NONE_SIG, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, **STOP_CFG),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, SIGNAL_ATTR, lambda *a, **k: signal)
    for key, value in EXTRA_STUB.items():
        setattr(stub, key, value)
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    if SHORT_SIG is not None:
        stub, calls, _ = _bar_stub(signal=SHORT_SIG)
        Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
        assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, st = _bar_stub(short=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, _ = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    if STOP_PCT is None:
        pytest.skip("bracket stop covered by package-specific tests")
    lower = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert ("cancel",) not in calls and ("close", True) not in calls
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    if SHORT_SIG is not None:
        upper = 100.0 * (100.0 + STOP_PCT) / 100.0
        stub, calls, _ = _bar_stub(short=True, signal=SHORT_SIG, avg_px_open=100.0)
        Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
        assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry_without_strategy_state():
    if STOP_PCT is None:
        pytest.skip("bracket stop rebuild covered by package-specific tests")
    lower = 200.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, lower + 0.5, 200.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(201.0, lower, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
