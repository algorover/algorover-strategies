import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_multi_dimensional_trend_tracking import (
    DynamicMultiDimensionalTrendTracking,
    DynamicMultiDimensionalTrendTrackingConfig,
)
from strategies.dynamic_multi_dimensional_trend_tracking import strategy as strategy_module
from strategies.dynamic_multi_dimensional_trend_tracking.strategy import (
    _PineRsi,
    _SignalState,
    _exit_prices,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DynamicMultiDimensionalTrendTracking
CONFIG_CLS = DynamicMultiDimensionalTrendTrackingConfig
SIZE_METHOD = "_entry_quantity"
SLUG = "dynamic-multi-dimensional-trend-tracking"
LEGACY_NOTIONAL = 0.1
STOP_PARAM = "stop_loss_percent"
INVALID = [
    {"order_fraction": 0.2, "max_total_exposure_fraction": 0.12},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
]


class DynamicMultiDimensionalTrendTrackingTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = DynamicMultiDimensionalTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.atr_length, 7)
        self.assertEqual(config.atr_multiplier, 0.8)
        self.assertEqual(config.ema_length, 9)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stop_loss_percent, 1.0)
        self.assertEqual(config.take_profit_multiplier, 3.0)
        self.assertEqual(config.order_fraction, 0.1)

    def test_rsi_uses_wilder_seed_and_source_thresholds(self):
        rsi = _PineRsi(period=2)

        self.assertIsNone(rsi.update(10.0))
        self.assertIsNone(rsi.update(12.0))
        self.assertAlmostEqual(rsi.update(11.0), 200.0 / 3.0)

        state = _SignalState(1, 0.8, 2, 2)
        state.direction = 1
        state.ema.update(9.0)
        state.atr.update = lambda high, low, close: 1.0
        state.rsi.update = lambda close: 50.0
        long_signal, short_signal, _, direction = state.update(11.0, 9.0, 10.0)
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)
        self.assertEqual(direction, 1)

    def test_exit_prices_preserve_long_and_short_formulas(self):
        self.assertEqual(
            _exit_prices(OrderSide.BUY, 100.0, 2.0, 1.0, 3.0),
            (99.0, 106.0),
        )
        self.assertEqual(
            _exit_prices(OrderSide.SELL, 100.0, 2.0, 1.0, 3.0),
            (101.0, 94.0),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = DynamicMultiDimensionalTrendTrackingConfig(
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
        bars_per_day = 24 * 60 // 3
        self.assertGreaterEqual(
            strategy_config.warmup_days * bars_per_day,
            max(strategy_config.atr_length, strategy_config.ema_length, strategy_config.rsi_length + 1),
        )

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "dynamic_multi_dimensional_trend_tracking",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, DynamicMultiDimensionalTrendTrackingConfig)
        self.assertIs(descriptor.strategy_cls, DynamicMultiDimensionalTrendTracking)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")


def _market_bar(close=100.0):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: close + 1.0),
                           low=SimpleNamespace(as_double=lambda: close - 1.0),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, in_position=False, open_orders=(), inflight=False, signal=(False, False),
              atr=2.0, pending_exit=None):
    calls = []
    state = {"in_position": in_position, "open_orders": list(open_orders), "inflight": inflight}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        cache=SimpleNamespace(orders_open=lambda **kw: state["open_orders"],
                              orders_inflight=lambda **kw: state["inflight"]),
        _exit_pending=False, _pending_exit_prices=pending_exit,
        _update=lambda bar: (*signal, atr, bar.close.as_double()),
        _has_open_position=lambda: state["in_position"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, close, atr: calls.append(("enter", side, close)),
    )
    for name in ("_unprotected", "_latch_exit", "_has_pending_orders"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


STOP_ORDER = SimpleNamespace(order_type=OrderType.STOP_MARKET)
LIMIT_ORDER = SimpleNamespace(order_type=OrderType.LIMIT)


def test_flat_signal_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=(False, True))
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_protected_position_is_held_and_never_adds():
    stub, calls, _ = _bar_stub(in_position=True, open_orders=[STOP_ORDER, LIMIT_ORDER],
                               signal=(True, False))
    Strategy.on_bar(stub, _market_bar())
    assert calls == []


def test_unprotected_position_cancels_closes_and_latches():
    stub, calls, state = _bar_stub(in_position=True, open_orders=[LIMIT_ORDER],
                                   signal=(True, False))
    Strategy.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["in_position"] = False
    state["open_orders"] = [LIMIT_ORDER]
    Strategy.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["open_orders"] = []
    Strategy.on_bar(stub, _market_bar(101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_position_awaiting_bracket_placement_is_not_closed():
    stub, calls, _ = _bar_stub(in_position=True, pending_exit=(99.0, 106.0))
    Strategy.on_bar(stub, _market_bar())
    assert calls == []


def test_stale_exit_prices_are_cleared_when_flat():
    stub, _, _ = _bar_stub(pending_exit=(99.0, 106.0))
    Strategy.on_bar(stub, _market_bar())
    assert stub._pending_exit_prices is None


def test_source_exits_are_reduce_only_on_actual_opened_quantity():
    submitted = []
    factory = SimpleNamespace(
        stop_market=lambda **kw: ("stop", kw), limit=lambda **kw: ("limit", kw),
    )
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        instrument=SimpleNamespace(make_price=lambda v: v),
        _pending_exit_prices=(99.0, 106.0), _exit_pending=False, order_factory=factory,
        submit_order=submitted.append,
        close_all_positions=lambda *a, **k: submitted.append("close"),
    )
    event = SimpleNamespace(instrument_id=INSTRUMENT, entry=OrderSide.BUY, quantity=0.003)
    Strategy.on_position_opened(stub, event)
    assert [(kind, kw["order_side"], kw["quantity"], kw["reduce_only"]) for kind, kw in submitted] == [
        ("stop", OrderSide.SELL, 0.003, True), ("limit", OrderSide.SELL, 0.003, True)]
    assert submitted[0][1]["trigger_price"] == 99.0 and submitted[1][1]["price"] == 106.0
