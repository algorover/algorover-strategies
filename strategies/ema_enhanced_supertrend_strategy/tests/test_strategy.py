from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_enhanced_supertrend_strategy as strategy_package
from strategies.ema_enhanced_supertrend_strategy.strategy import EmaState
from strategies.ema_enhanced_supertrend_strategy.strategy import PineAtrState
from strategies.ema_enhanced_supertrend_strategy.strategy import PineSupertrendState


class EmaEnhancedSupertrendRulesTest(unittest.TestCase):
    def test_wilder_atr_uses_sma_seed_then_rma_updates(self) -> None:
        atr = PineAtrState(period=2, use_wilder=True)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertEqual(atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertEqual(atr.update(14.0, 12.0, 13.0), 2.25)

    def test_alternate_atr_uses_rolling_sma(self) -> None:
        atr = PineAtrState(period=2, use_wilder=False)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertEqual(atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertEqual(atr.update(14.0, 12.0, 13.0), 2.5)

    def test_supertrend_flips_short_and_back_long(self) -> None:
        state = PineSupertrendState(period=1, multiplier=1.0, use_wilder_atr=True)
        self.assertEqual(state.update(11.0, 9.0, 10.0), (1, False))
        self.assertEqual(state.update(9.0, 7.0, 7.0), (-1, True))
        self.assertEqual(state.update(13.0, 11.0, 13.0), (1, True))

    def test_slow_ema_is_seeded_but_does_not_change_trend_state(self) -> None:
        ema = EmaState(period=3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_invalid_indicator_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            PineAtrState(period=0, use_wilder=True)
        with self.assertRaisesRegex(ValueError, "ATR multiplier"):
            PineSupertrendState(period=10, multiplier=0.0, use_wilder_atr=True)
        with self.assertRaisesRegex(ValueError, "EMA period"):
            EmaState(period=0)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from strategies.ema_enhanced_supertrend_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = EmaEnhancedSupertrendStrategy._qty(stub, 100.0)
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
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaEnhancedSupertrendStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaEnhancedSupertrendStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.63939)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR_TYPE_V3, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
                           volume=SimpleNamespace(as_double=lambda: 100.0), ts_event=10**19)
from strategies.ema_enhanced_supertrend_strategy import (  # noqa: E402
    EmaEnhancedSupertrendStrategy,
    EmaEnhancedSupertrendStrategyConfig,
)

BAR_TYPE_V3 = BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, trend=(1, False), record=True,
              avg_px_open=100.0):
    calls = []
    state = {"long": long, "short": short,
             "positions": [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else [],
             "record": record}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE_V3, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            state["positions"] if state["record"] or "strategy_id" not in kw else [])),
        supertrend=SimpleNamespace(update=lambda h, l, c: trend),
        ema=SimpleNamespace(update=lambda c: None),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda side, price: calls.append(("open", side, price)),
    )
    for name in ("_process_bar", "_enter", "_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(EmaEnhancedSupertrendStrategy, name), stub))
    return stub, calls, state


def _run(stub, high, low, close):
    EmaEnhancedSupertrendStrategy.on_bar(stub, _market_bar(high, low, close))


def test_flat_flip_opens_through_sizing():
    stub, calls, _ = _bar_stub(trend=(-1, True))
    _run(stub, 101.0, 99.0, 100.0)
    assert calls == [("open", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True, trend=(1, True))
    _run(stub, 101.0, 99.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    # Still exposed: nothing opens.
    EmaEnhancedSupertrendStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "open"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    EmaEnhancedSupertrendStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("open", OrderSide.BUY, 100.0)


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(long=True, trend=(-1, True))
    _run(stub, 101.0, 99.0, 100.0)
    state["positions"] = []
    stub._has_pending_orders = lambda: True
    EmaEnhancedSupertrendStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "open"]


def test_percent_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, 109.99, 100.0, 105.0)
    assert calls == []
    _run(stub, 110.0, 100.0, 105.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restarted_position_is_protected_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _run(stub, 185.0, 180.0, 181.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    _run(stub, 101.0, 99.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, trend=(-1, True))
    stub._exit_pending = True
    _run(stub, 101.0, 99.0, 100.0)
    assert not [c for c in calls if c[0] == "open"]
    state["long"] = False
    state["positions"] = []
    stub._has_pending_orders = lambda: True
    _run(stub, 101.0, 99.0, 100.0)
    assert not [c for c in calls if c[0] == "open"] and stub._exit_pending is True
    stub._has_pending_orders = lambda: False
    _run(stub, 101.0, 99.0, 100.0)
    assert stub._exit_pending is False and calls[-1] == ("open", OrderSide.SELL, 100.0)


def test_same_side_flip_does_not_trade():
    stub, calls, _ = _bar_stub(long=True, trend=(1, True))
    _run(stub, 101.0, 99.0, 100.0)
    assert calls == []


def test_fixed_quantity_mapping_uses_real_median_price():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63939.3 / (100000.0 * 10.0), abs=1e-6)
    assert "quantity" not in cfg


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaEnhancedSupertrendStrategy(_config(**overrides))
