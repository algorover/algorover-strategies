from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.g_trend_ema_atr as package
from strategies.g_trend_ema_atr.strategy import GTrendEmaAtrConfig
from strategies.g_trend_ema_atr.strategy import exit_levels
from strategies.g_trend_ema_atr.strategy import update_signals


class SignalUpdateTest(unittest.TestCase):
    def base_arguments(self) -> dict:
        """Return a complete input mapping so tests override only relevant state."""
        return {
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "previous_close": None,
            "previous_upper": None,
            "previous_lower": None,
            "bars_since_cross_up": None,
            "bars_since_cross_down": None,
            "previous_ema": None,
            "previous_atr": None,
            "atr_seed": (),
            "length": 100,
            "ema_length": 50,
            "atr_length": 14,
        }

    def test_initial_bar_preserves_pine_nz_and_na_state(self) -> None:
        result = update_signals(**self.base_arguments())
        self.assertEqual(result.upper, 100.0)
        self.assertEqual(result.lower, 0.0)
        self.assertIsNone(result.bullish)
        self.assertEqual(result.ema, 100.0)
        self.assertIsNone(result.atr)
        self.assertIsNone(result.direction)

    def test_atr_uses_sma_seed_then_pine_rma(self) -> None:
        arguments = self.base_arguments()
        arguments.update(
            atr_length=3,
            previous_close=100.0,
            high=102.0,
            low=99.0,
            atr_seed=(2.0, 4.0),
        )
        seeded = update_signals(**arguments)
        self.assertEqual(seeded.atr, 3.0)
        arguments.update(previous_atr=3.0, atr_seed=(), high=106.0, low=102.0)
        smoothed = update_signals(**arguments)
        self.assertEqual(smoothed.atr, 4.0)

    def test_long_and_short_conditions_preserve_fmz_direction(self) -> None:
        arguments = self.base_arguments()
        arguments.update(
            previous_close=101.0,
            previous_upper=102.0,
            previous_lower=99.0,
            bars_since_cross_up=1,
            bars_since_cross_down=0,
            previous_ema=110.0,
            previous_atr=2.0,
        )
        long_result = update_signals(**arguments)
        self.assertEqual(long_result.direction, OrderSide.BUY)
        arguments.update(
            close=120.0,
            previous_close=119.0,
            previous_upper=118.0,
            previous_lower=110.0,
            bars_since_cross_up=0,
            bars_since_cross_down=1,
            previous_ema=110.0,
        )
        short_result = update_signals(**arguments)
        self.assertEqual(short_result.direction, OrderSide.SELL)


class ExitLevelTest(unittest.TestCase):
    def test_levels_use_current_close_and_atr_multipliers(self) -> None:
        self.assertEqual(
            exit_levels(100.0, 3.0, 2.0, 4.0),
            {
                "long_stop_loss": 94.0,
                "long_take_profit": 112.0,
                "short_stop_loss": 106.0,
                "short_take_profit": 88.0,
            },
        )


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_defaults_and_two_hour_bar(self) -> None:
        config = GTrendEmaAtrConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.length, 100)
        self.assertEqual(config.ema_length, 50)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.stop_loss_atr_multiplier, 2.0)
        self.assertEqual(config.take_profit_atr_multiplier, 4.0)
        self.assertEqual(config.warmup_days, 10)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.g_trend_ema_atr import strategy as strategy_module
from strategies.g_trend_ema_atr.strategy import GTrendEmaAtr as _Strategy


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.g_trend_ema_atr.strategy as strategy_module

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

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "g-trend-ema-atr"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = "V3TEST-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=50.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * 10.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 20.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return GTrendEmaAtrConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Former fixed 1.0 HYPE at the 61.133 USDT benchmark-window median close.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(61.133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_atr_multiplier"]["constraints"]["minimum"] > 0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss_atr_multiplier": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def _px(value):
    return _NS(as_double=lambda: value)


def _bar(high, low, close=100.0):
    return _NS(bar_type=V3_BAR, high=_px(high), low=_px(low), close=_px(close))


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=5.0,
                   stop_loss_atr_multiplier=2.0, take_profit_atr_multiplier=4.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        stop_order=None, take_profit_order=None, pending_reversal=None, _exit_pending=False,
        _apply_bar=lambda bar: _NS(direction={"BUY": _Side.BUY, "SELL": _Side.SELL}.get(signal), atr=2.0),
        _has_orders=lambda: state["pending"],
        _refresh_exit_orders=lambda levels, is_long: calls.append(("refresh", is_long)),
        _submit_bracket=lambda side, levels, price: calls.append(("enter", side, price)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_long_stop_from_average_entry_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _bar(100.0, 95.01))
    assert ("close", V3_INSTRUMENT, True) not in calls
    _Strategy.on_bar(stub, _bar(100.0, 95.0))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _bar(104.99, 99.0))
    assert ("close", V3_INSTRUMENT, True) not in calls
    _Strategy.on_bar(stub, _bar(105.0, 99.0))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_recorded_state_is_protected_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _bar(200.0, 190.0))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _Strategy.on_bar(stub2, _bar(101.0, 99.9))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal="BUY")
    stub._exit_pending = True
    _Strategy.on_bar(stub, _bar(100.1, 99.9))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _bar(100.1, 99.9))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(long=True, signal="SELL")
    _Strategy.on_bar(stub, _bar(100.1, 99.9))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub.pending_reversal[0] == _Side.SELL
    pending = stub.pending_reversal
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub.pending_reversal = pending
    state["positions"] = []
    state["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub.pending_reversal = pending
    state["pending"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.SELL, 100.0) and stub.pending_reversal is None


def test_flat_entry_same_side_hold_and_pending_guard():
    stub, calls, _ = _stub(signal="BUY")
    _Strategy.on_bar(stub, _bar(100.1, 99.9))
    assert calls[-1] == ("enter", _Side.BUY, 100.0)
    stub2, calls2, _ = _stub(long=True, signal="BUY")
    _Strategy.on_bar(stub2, _bar(100.1, 99.9))
    assert calls2 == [("refresh", True)]
    stub3, calls3, _ = _stub(signal="BUY", pending=True)
    _Strategy.on_bar(stub3, _bar(100.1, 99.9))
    assert not [c for c in calls3 if c[0] == "enter"]


def test_bracket_quantity_comes_from_managed_sizing():
    submitted = []
    bracket = _NS(orders=[object(), "sl", "tp"])
    stub = _NS(instrument=_NS(make_price=lambda v: v), config=_NS(instrument_id=V3_INSTRUMENT),
               _qty=lambda price: None, stop_order=None, take_profit_order=None,
               order_factory=_NS(bracket=lambda **kw: submitted.append(kw) or bracket),
               submit_order_list=lambda order_list: submitted.append("submitted"))
    levels = strategy_module.exit_levels(100.0, 2.0, 2.0, 4.0)
    _Strategy._submit_bracket(stub, _Side.BUY, levels, 100.0)
    assert submitted == []
    stub._qty = lambda price: 0.93
    _Strategy._submit_bracket(stub, _Side.BUY, levels, 100.0)
    assert submitted[0]["quantity"] == 0.93 and submitted[-1] == "submitted"
    assert (stub.stop_order, stub.take_profit_order) == ("sl", "tp")


def test_reversal_levels_use_signal_close_and_atr():
    stub, calls, _ = _stub(short=True, signal="BUY")
    _Strategy.on_bar(stub, _bar(100.1, 99.9))
    side, levels, price = stub.pending_reversal
    assert side == _Side.BUY and price == 100.0
    assert levels["long_stop_loss"] == 96.0 and levels["long_take_profit"] == 108.0


if __name__ == "__main__":
    unittest.main()
