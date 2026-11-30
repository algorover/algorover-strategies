import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.swing_hull_rsi_ema_strategy import SwingHullRsiEmaStrategy
from strategies.swing_hull_rsi_ema_strategy import SwingHullRsiEmaStrategyConfig
from strategies.swing_hull_rsi_ema_strategy.strategy import SignalInputs
from strategies.swing_hull_rsi_ema_strategy.strategy import evaluate_signals


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = SwingHullRsiEmaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            period=500,
            rsi_length=14,
            over_sold=70.0,
            over_bought=30.0,
            fast_length=59,
            fast_length_l=82,
            slow_length=96,
            slow_length_l=95,
            stop_loss=75.0,
        )
        strategy = SwingHullRsiEmaStrategy(config)
        self.assertEqual(strategy.config.period, 500)
        self.assertEqual(strategy.config.stop_loss, 75.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = SwingHullRsiEmaStrategyConfig(**values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days * 48, config.period + round(config.period**0.5))

    def test_long_entry_and_long_exit_preserve_source_direction(self):
        signals = evaluate_signals(
            SignalInputs(
                close=99.0,
                previous_close=101.0,
                hull=105.0,
                previous_hull=104.0,
                fast_ema=100.0,
                previous_fast_ema=100.0,
                slow_ema=102.0,
                rsi=71.0,
                previous_rsi=69.0,
                over_sold=70.0,
                over_bought=30.0,
            )
        )
        self.assertTrue(signals.enter_long)
        self.assertTrue(signals.close_long)
        self.assertFalse(signals.enter_short)

    def test_short_entry_and_short_exit_preserve_source_direction(self):
        signals = evaluate_signals(
            SignalInputs(
                close=99.0,
                previous_close=101.0,
                hull=103.0,
                previous_hull=104.0,
                fast_ema=98.0,
                previous_fast_ema=100.0,
                slow_ema=100.0,
                rsi=29.0,
                previous_rsi=31.0,
                over_sold=70.0,
                over_bought=30.0,
            )
        )
        self.assertTrue(signals.enter_short)
        self.assertTrue(signals.close_short)
        self.assertFalse(signals.enter_long)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.swing_hull_rsi_ema_strategy import strategy as strategy_module
from strategies.swing_hull_rsi_ema_strategy.strategy import SwingHullRsiEmaStrategy as _Strategy
from strategies.swing_hull_rsi_ema_strategy.strategy import SwingHullRsiEmaStrategyConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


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
    assert event["strategy_slug"] == _manifest()["slug"] == "swing-hull-rsi-ema-strategy"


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
    return _Config(**cfg)


@pytest.mark.parametrize("overrides", [{'order_fraction': 1.2}, {'max_total_exposure_fraction': 1.5}, {'stop_loss': 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ['stop_loss']:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from strategies.swing_hull_rsi_ema_strategy.strategy import Signals as _Signals


def _bar_stub(*, long=False, short=False, pending=False, signals=None, positions=None):
    calls = []
    if positions is None:
        positions = [SimpleNamespace(avg_px_open=100.0, is_long=long, quantity=5.0)] if (long or short) else []
    state = {"positions": positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda close: None if signals is None else SimpleNamespace(close=close),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _submit_stop=lambda side, qty, ref: calls.append(("stop", side, qty, ref)),
    )
    for name in ("_latch_exit", "_is_flat", "_protect_position", "_close_position"):
        setattr(stub, name, MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close), ts_event=10)


def _sig(**kw):
    base = dict(enter_long=False, enter_short=False, close_long=False, close_short=False)
    base.update(kw)
    return _Signals(**base)


def _run(stub, sig, close=100.0):
    with patch.object(strategy_module, "evaluate_signals", return_value=sig):
        _Strategy.on_bar(stub, _market_bar(close))


def test_flat_entry_when_idle():
    stub, calls, _ = _bar_stub(signals=True)
    _run(stub, _sig(enter_long=True))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flat_with_leftover_orders_cancels_instead_of_opening():
    stub, calls, _ = _bar_stub(signals=True, pending=True)
    _run(stub, _sig(enter_long=True))
    assert calls == [("cancel", INSTRUMENT)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, pending=True, signals=True)
    _run(stub, _sig(enter_long=True), close=101.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"] = []
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_named_exit_closes_reduce_only_and_same_side_does_not_add():
    stub, calls, _ = _bar_stub(long=True, pending=True, signals=True)
    _run(stub, _sig(close_long=True, enter_long=True))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(long=True, pending=True, signals=True)
    _run(stub, _sig(enter_long=True))
    assert calls == []


def test_restart_position_without_resting_stop_rebuilds_it_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, pending=False, signals=True)
    _run(stub, _sig())
    assert calls == [("stop", OrderSide.SELL, 5.0, 100.0)]


def test_net_position_without_strategy_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, positions=[], signals=True)
    _run(stub, _sig(enter_short=True))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=True)
    stub._exit_pending = True
    _run(stub, _sig(enter_long=True))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _run(stub, _sig(enter_long=True))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_entry_pairs_market_order_with_reduce_only_stop():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss=75.0),
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                   make_price=lambda p: round(p, 2)),
        _qty=lambda price: 3.0,
        order_factory=SimpleNamespace(
            market=lambda **kw: ("market", kw),
            stop_market=lambda **kw: ("stop", kw)),
        submit_order=submitted.append,
    )
    stub._stop_distance = MethodType(_Strategy._stop_distance, stub)
    stub._submit_stop = MethodType(_Strategy._submit_stop, stub)
    _Strategy._enter(stub, OrderSide.BUY, 100.0)
    assert submitted[0][0] == "market" and submitted[0][1]["quantity"] == 3.0
    assert submitted[1][0] == "stop"
    assert submitted[1][1]["reduce_only"] is True
    assert submitted[1][1]["order_side"] == OrderSide.SELL
    assert submitted[1][1]["trigger_price"] == pytest.approx(92.5)


if __name__ == "__main__":
    unittest.main()
