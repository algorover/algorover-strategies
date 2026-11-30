import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_golden_cross_trend_tracking import (
    DualEmaGoldenCrossTrendTracking,
    DualEmaGoldenCrossTrendTrackingConfig,
)
from strategies.dual_ema_golden_cross_trend_tracking.strategy import _WilderAtr
from strategies.dual_ema_golden_cross_trend_tracking import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
STRATEGY_CLS = DualEmaGoldenCrossTrendTracking
SIZING = "_qty"


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualEmaGoldenCrossTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=21,
            slow_length=55,
            fixed_stop_enabled=False,
            fixed_stop_fraction=0.1,
            atr_stop_enabled=True,
            atr_length=14,
            atr_stop_multiple=1.5,
            atr_take_profit_multiple=1.0,
            trade_asian_session=True,
            trade_european_session=True,
            trade_us_session=True,
            close_outside_sessions=True,
        )
        self.assertEqual(config.fast_length, 21)
        self.assertEqual(config.slow_length, 55)
        self.assertEqual(config.atr_stop_multiple, 1.5)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualEmaGoldenCrossTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length)

    def test_cross_signal_preserves_both_directions(self):
        signal = DualEmaGoldenCrossTrendTracking._cross_signal
        self.assertEqual(
            signal(previous_fast=9.0, previous_slow=10.0, fast=11.0, slow=10.0, ready=True),
            OrderSide.BUY,
        )
        self.assertEqual(
            signal(previous_fast=11.0, previous_slow=10.0, fast=9.0, slow=10.0, ready=True),
            OrderSide.SELL,
        )
        self.assertIsNone(
            signal(previous_fast=9.0, previous_slow=10.0, fast=9.5, slow=10.0, ready=True)
        )

    def test_wilder_atr_uses_sma_seed_then_recursive_updates(self):
        atr = _WilderAtr(3)
        atr.update(high=11.0, low=9.0, close=10.0)
        atr.update(high=13.0, low=10.0, close=12.0)
        atr.update(high=14.0, low=11.0, close=13.0)
        self.assertTrue(atr.initialized)
        self.assertAlmostEqual(atr.value, 8.0 / 3.0)
        atr.update(high=17.0, low=12.0, close=16.0)
        self.assertAlmostEqual(atr.value, 31.0 / 9.0)

    def test_all_default_sessions_cover_the_full_day(self):
        self.assertTrue(DualEmaGoldenCrossTrendTracking._in_session(0, 17 * 60, 3 * 60))
        self.assertTrue(DualEmaGoldenCrossTrendTracking._in_session(7 * 60, 2 * 60, 12 * 60))
        self.assertTrue(DualEmaGoldenCrossTrendTracking._in_session(16 * 60, 8 * 60, 17 * 60))

    def test_invalid_ema_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fast_length"):
            DualEmaGoldenCrossTrendTracking(
                DualEmaGoldenCrossTrendTrackingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
                    ),
                    fast_length=55,
                    slow_length=21,
                )
            )


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, side=None, pending=False, signal=None,
              in_session=True):
    calls = []
    state = {"long": long, "short": short, "positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, close_outside_sessions=True,
                               atr_stop_enabled=True, fixed_stop_enabled=False,
                               atr_stop_multiple=1.5, atr_take_profit_multiple=1.0,
                               fixed_stop_fraction=0.1),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(value=2.0, initialized=True),
        _position_side=side, _atr_stop_price=0.0, _take_profit_price=0.0,
        _fixed_stop_price=0.0, _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: calls.append(("advance", trade)) or (signal if trade else None),
        _can_trade_at=lambda ts: in_session,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_set_brackets", "_bracket_hit",
                 "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=0,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _orders(calls):
    return [c for c in calls if c[0] != "advance"]


def test_flat_cross_enters_and_sets_open_anchored_brackets():
    stub, calls, _ = _bar_stub(signal=OrderSide.BUY)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.5)]
    assert stub._position_side == OrderSide.BUY
    assert stub._atr_stop_price == pytest.approx(97.0)
    assert stub._take_profit_price == pytest.approx(102.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side=OrderSide.SELL, signal=OrderSide.BUY)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 100.5)
    assert stub._position_side is None
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert _orders(calls)[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._position_side == OrderSide.BUY
    assert stub._atr_stop_price == pytest.approx(97.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, signal=OrderSide.SELL)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, side=OrderSide.BUY, signal=OrderSide.SELL)
    STRATEGY_CLS.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_atr_stop_latches_reduce_only_close_and_still_advances():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, signal=OrderSide.SELL)
    stub._atr_stop_price, stub._take_profit_price = 97.0, 102.0
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0, 97.0, 98.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert ("advance", False) in calls
    assert stub._exit_pending is True and stub._position_side is None
    assert stub._deferred_entry is None


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=OrderSide.BUY)
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_session_close_and_untracked_position_exit_reduce_only():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, in_session=False,
                               signal=OrderSide.SELL)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert calls[-1] == ("advance", False)
    stub2, calls2, _ = _bar_stub(long=True, side=None)
    STRATEGY_CLS.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert ("close", INSTRUMENT, True) in calls2


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualEmaGoldenCrossTrendTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"atr_stop_enabled": False, "fixed_stop_enabled": False},
    {"fixed_stop_fraction": 0.0005},
    {"fixed_stop_fraction": 1.0},
    {"atr_stop_multiple": 0.05},
    {"atr_length": 60},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # One BTC at the benchmark-window median daily close (63924.6 USDT) over 100000 x 1.
    assert strategy.config.order_fraction == pytest.approx(63924.6 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["fixed_stop_fraction"]["constraints"]["minimum"] > 0
    assert definitions["atr_stop_multiple"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
