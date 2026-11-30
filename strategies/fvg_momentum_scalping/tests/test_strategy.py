from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.fvg_momentum_scalping as package
from strategies.fvg_momentum_scalping.strategy import FvgMomentumScalpingConfig
from strategies.fvg_momentum_scalping.strategy import fvg_signal
from strategies.fvg_momentum_scalping.strategy import trailing_stop


class SignalTest(unittest.TestCase):
    def test_bullish_fvg_enters_long_with_source_target(self) -> None:
        result = fvg_signal(
            [(90.0, 100.0, 95.0), (101.0, 108.0, 105.0), (102.0, 110.0, 106.0), (104.0, 112.0, 109.0)],
            long_target_multiplier=1.0012,
            short_target_multiplier=0.994,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.side, OrderSide.BUY)
        self.assertAlmostEqual(result.take_profit_price, 112.1344)

    def test_bearish_fvg_enters_short_with_source_target(self) -> None:
        result = fvg_signal(
            [(100.0, 110.0, 105.0), (90.0, 99.0, 95.0), (88.0, 98.0, 93.0), (86.0, 96.0, 90.0)],
            long_target_multiplier=1.0012,
            short_target_multiplier=0.994,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.side, OrderSide.SELL)
        self.assertAlmostEqual(result.take_profit_price, 85.484)

    def test_midpoint_rejects_bullish_gap_without_momentum(self) -> None:
        result = fvg_signal(
            [(90.0, 100.0, 95.0), (101.0, 108.0, 105.0), (102.0, 110.0, 106.0), (99.0, 112.0, 100.0)],
            long_target_multiplier=1.0012,
            short_target_multiplier=0.994,
        )
        self.assertIsNone(result)


class StopTest(unittest.TestCase):
    def test_long_stop_uses_higher_source_candidate(self) -> None:
        result = trailing_stop(
            [(100.0, 110.0, 105.0), (102.0, 112.0, 108.0), (104.0, 114.0, 110.0)],
            side=OrderSide.BUY,
            entry_price=101.0,
            long_fvg_multiplier=0.997,
            long_entry_multiplier=0.995,
            short_fvg_multiplier=1.003,
            short_entry_multiplier=1.005,
        )
        self.assertAlmostEqual(result, 100.495)

    def test_short_stop_uses_lower_source_candidate(self) -> None:
        result = trailing_stop(
            [(100.0, 110.0, 105.0), (102.0, 112.0, 108.0), (104.0, 114.0, 110.0)],
            side=OrderSide.SELL,
            entry_price=120.0,
            long_fvg_multiplier=0.997,
            long_entry_multiplier=0.995,
            short_fvg_multiplier=1.003,
            short_entry_multiplier=1.005,
        )
        self.assertAlmostEqual(result, 114.342)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_defaults_and_marketplace_slug(self) -> None:
        config = FvgMomentumScalpingConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(config.lookback_bars, 3)
        self.assertEqual(config.long_target_multiplier, 1.0012)
        self.assertEqual(config.short_target_multiplier, 0.994)
        self.assertEqual(config.long_fvg_stop_multiplier, 0.997)
        self.assertEqual(config.long_entry_stop_multiplier, 0.995)
        self.assertEqual(config.short_fvg_stop_multiplier, 1.003)
        self.assertEqual(config.short_entry_stop_multiplier, 1.005)
        self.assertEqual(config.warmup_days, 4)

        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text())
        self.assertEqual(metadata["slug"], "fvg-momentum-scalping")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.fvg_momentum_scalping import strategy as strategy_module
from strategies.fvg_momentum_scalping.strategy import FvgMomentumScalping as _Strategy


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.fvg_momentum_scalping.strategy as strategy_module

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

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "fvg-momentum-scalping"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = "V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=50.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * 10.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 20.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return FvgMomentumScalpingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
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
    for name in ("long_fvg_stop_multiplier", "long_entry_stop_multiplier",
                 "short_fvg_stop_multiplier", "short_entry_stop_multiplier"):
        assert definitions[name]["constraints"]["minimum"] > 0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
    {"long_entry_stop_multiplier": 1.0}, {"short_fvg_stop_multiplier": 1.0},
    {"long_fvg_stop_multiplier": 0.4}, {"short_entry_stop_multiplier": 1.6},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def _px(value):
    return _NS(as_double=lambda: value)


def _bar(high, low, close=100.0):
    return _NS(bar_type=V3_BAR, high=_px(high), low=_px(low), close=_px(close))


def _stub(*, long=False, short=False, pending=False, decision=None, avg_px_open=100.0,
          open_positions=None, stop_order=None, bars=4):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open, quantity=1.5)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(make_price=lambda v: round(v, 4)),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, long_target_multiplier=1.0012,
                   short_target_multiplier=0.994, long_fvg_stop_multiplier=0.997,
                   long_entry_stop_multiplier=0.995, short_fvg_stop_multiplier=1.003,
                   short_entry_stop_multiplier=1.005),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        bars=[_bar(101.0, 99.0)] * (bars - 1), stop_order=stop_order, target_order=None,
        pending_reversal=None, _exit_pending=False,
        _has_orders=lambda: state["pending"],
        _update_stop=lambda side: calls.append(("trail", side)),
        _update_target=lambda tp: calls.append(("target", tp)),
        _submit_bracket=lambda side, tp: calls.append(("enter", side, tp)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        order_factory=_NS(stop_market=lambda **kw: _NS(kind="stop", is_closed=False, **kw)),
        submit_order=lambda order: calls.append(("stop", order.order_side, order.trigger_price,
                                                 order.quantity, order.reduce_only)),
    )
    stub.bars = list(stub.bars)
    for name in ("_unprotected", "_latch_exit", "_is_flat", "_price_bars", "_current_stop"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _run(stub, bar, decision=None):
    stub.bars.append(bar)
    with _patch.object(strategy_module, "fvg_signal", return_value=decision):
        stub.bars.pop()
        _Strategy.on_bar(stub, bar)


def test_live_stop_order_keeps_position_and_trails():
    stub, calls, _ = _stub(long=True, stop_order=_NS(is_closed=False))
    _run(stub, _bar(101.0, 50.0))
    assert calls == [("trail", OrderSide.BUY)] and stub._exit_pending is False


def test_restart_rebuilds_reduce_only_stop_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _run(stub, _bar(101.0, 99.6))
    # max(3-bar low 99 x 0.997, entry 100 x 0.995) = 99.5
    assert calls[0] == ("stop", OrderSide.SELL, 99.5, 1.5, True)
    assert stub.stop_order is not None and stub._exit_pending is False
    stub2, calls2, _ = _stub(short=True, avg_px_open=100.0)
    _run(stub2, _bar(100.4, 99.0))
    assert calls2[0] == ("stop", OrderSide.BUY, 100.5, 1.5, True)


def test_restart_breached_or_unrecorded_position_closes_through_latch():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _run(stub, _bar(101.0, 99.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub2, calls2, _ = _stub(short=True, open_positions=[])
    _run(stub2, _bar(100.1, 99.9))
    assert calls2 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    decision = strategy_module.SignalDecision(OrderSide.BUY, 105.0)
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _run(stub, _bar(101.0, 99.0), decision)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(101.0, 99.0), decision)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 105.0)


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    decision = strategy_module.SignalDecision(OrderSide.SELL, 95.0)
    stub, calls, state = _stub(long=True, stop_order=_NS(is_closed=False))
    _run(stub, _bar(101.0, 99.0), decision)
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub.pending_reversal == (OrderSide.SELL, 95.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub.pending_reversal = (OrderSide.SELL, 95.0)
    state["positions"] = []
    state["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub.pending_reversal = (OrderSide.SELL, 95.0)
    state["pending"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 95.0) and stub.pending_reversal is None


def test_flat_entry_same_side_target_and_pending_guard():
    buy = strategy_module.SignalDecision(OrderSide.BUY, 105.0)
    stub, calls, _ = _stub()
    _run(stub, _bar(101.0, 99.0), buy)
    assert calls == [("enter", OrderSide.BUY, 105.0)]
    stub2, calls2, _ = _stub(long=True, stop_order=_NS(is_closed=False))
    _run(stub2, _bar(101.0, 99.0), buy)
    assert calls2 == [("trail", OrderSide.BUY), ("target", 105.0)]
    stub3, calls3, _ = _stub(pending=True)
    _run(stub3, _bar(101.0, 99.0), buy)
    assert calls3 == []


def test_bracket_quantity_comes_from_managed_sizing():
    submitted = []
    bracket = _NS(orders=[object(), "sl", "tp"])
    stub = _NS(instrument=_NS(make_price=lambda v: v), bars=[_bar(101.0, 99.0, 100.0)] * 3,
               config=_NS(instrument_id=V3_INSTRUMENT), _current_stop=lambda side, ref: 99.5,
               _qty=lambda price: None, stop_order=None, target_order=None,
               order_factory=_NS(bracket=lambda **kw: submitted.append(kw) or bracket),
               submit_order_list=lambda order_list: submitted.append("submitted"))
    _Strategy._submit_bracket(stub, OrderSide.BUY, 105.0)
    assert submitted == []
    stub._qty = lambda price: 0.61
    _Strategy._submit_bracket(stub, OrderSide.BUY, 105.0)
    assert submitted[0]["quantity"] == 0.61 and submitted[-1] == "submitted"
    assert (stub.stop_order, stub.target_order) == ("sl", "tp")


if __name__ == "__main__":
    unittest.main()
