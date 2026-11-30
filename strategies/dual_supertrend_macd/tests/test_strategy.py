from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.dual_supertrend_macd.strategy import DualSupertrendMacdStrategyConfig
from strategies.dual_supertrend_macd.strategy import PineMacd
from strategies.dual_supertrend_macd.strategy import PineMovingAverage
from strategies.dual_supertrend_macd.strategy import PineSupertrend
from strategies.dual_supertrend_macd.strategy import entry_signal
from strategies.dual_supertrend_macd.strategy import should_exit_long
from strategies.dual_supertrend_macd.strategy import should_exit_short


class DualSupertrendMacdRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualSupertrendMacdStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            trade_direction="both",
            fast_length=12,
            slow_length=26,
            signal_length=9,
            oscillator_ma_type="EMA",
            signal_ma_type="EMA",
            supertrend_period_1=10,
            supertrend_factor_1=3.0,
            supertrend_period_2=20,
            supertrend_factor_2=5.0,
        )
        self.assertEqual(config.trade_direction, "both")
        self.assertEqual((config.fast_length, config.slow_length, config.signal_length), (12, 26, 9))
        self.assertEqual((config.supertrend_factor_1, config.supertrend_factor_2), (3.0, 5.0))

    def test_entry_and_exit_rules_preserve_source_direction(self) -> None:
        self.assertEqual(entry_signal(-1, -1, 0.5, "both"), "LONG")
        self.assertEqual(entry_signal(1, 1, -0.5, "both"), "SHORT")
        self.assertIsNone(entry_signal(-1, -1, 0.5, "short"))
        self.assertIsNone(entry_signal(1, -1, -0.5, "both"))
        self.assertTrue(should_exit_long(-1, 1, 0.5))
        self.assertTrue(should_exit_long(-1, -1, -0.1))
        self.assertTrue(should_exit_short(-1, 1, -0.5))
        self.assertTrue(should_exit_short(1, 1, 0.1))
        self.assertFalse(should_exit_long(-1, -1, 0.0))
        self.assertFalse(should_exit_short(1, 1, 0.0))

    def test_supertrend_uses_pine_direction_signs(self) -> None:
        indicator = PineSupertrend(factor=0.1, atr_period=1)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), 1)
        self.assertEqual(indicator.update(14.0, 12.0, 13.0), -1)
        self.assertEqual(indicator.update(10.0, 8.0, 9.0), 1)

    def test_moving_average_types_and_macd_warmup(self) -> None:
        ema = PineMovingAverage(length=3, average_type="EMA")
        self.assertEqual(ema.update(2.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        sma = PineMovingAverage(length=3, average_type="SMA")
        self.assertIsNone(sma.update(1.0))
        self.assertIsNone(sma.update(2.0))
        self.assertEqual(sma.update(3.0), 2.0)
        macd = PineMacd(2, 3, 2, "SMA", "SMA")
        self.assertIsNone(macd.update(1.0))
        self.assertIsNone(macd.update(2.0))
        self.assertIsNone(macd.update(3.0))
        self.assertIsNotNone(macd.update(4.0))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualSupertrendMacdStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])
        bars_per_day = 48
        self.assertGreaterEqual(config.warmup_days * bars_per_day, config.slow_length + config.signal_length - 1)

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dual_supertrend_macd", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(descriptor)


# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dual_supertrend_macd import strategy as _module
from strategies.dual_supertrend_macd.strategy import DualSupertrendMacdStrategy as _Strategy
from strategies.dual_supertrend_macd.strategy import DualSupertrendMacdStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-supertrend-macd"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"trade_direction": "sideways"}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.0061146)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stop_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stop_stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_stop_hit_uses_actual_average_entry_with_scaled_boundaries():
    stub, _, _ = _stop_stub(long=True, avg_px_open=100.0)
    assert stub._stop_hit(101.0, 90.01, is_long=True) is False
    assert stub._stop_hit(101.0, 90.0, is_long=True) is True
    stub2, _, _ = _stop_stub(short=True, avg_px_open=100.0)
    assert stub2._stop_hit(109.99, 99.0, is_long=False) is False
    assert stub2._stop_hit(110.0, 99.0, is_long=False) is True
    stub3, _, _ = _stop_stub(long=True, open_positions=[])
    assert stub3._stop_hit(101.0, 99.0, is_long=True) is True


def _flip_stub(signal, **kwargs):
    stub, calls, state = _stop_stub(**kwargs)
    stub._update = lambda bar: ({_OrderSide.BUY: "LONG", _OrderSide.SELL: "SHORT"}.get(signal), False, False)
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(_OrderSide.BUY, short=True)
    _Strategy._process_bar(stub, _market_bar(102.0, 98.0, 101.0), allow_orders=True)
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 101.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _flip_stub(_OrderSide.SELL, long=True)
    _Strategy._process_bar(stub, _market_bar(102.0, 98.0, 99.0), allow_orders=True)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(_OrderSide.SELL, long=True)
    _Strategy._process_bar(stub2, _market_bar(102.0, 98.0, 99.0), allow_orders=True)
    state2["positions"] = []
    state2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _flip_stub(_OrderSide.SELL, long=True, avg_px_open=100.0)
    _Strategy._process_bar(stub, _market_bar(101.0, 89.9, 90.5), allow_orders=True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _flip_stub(_OrderSide.BUY, pending=True)
    stub._exit_pending = True
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _flip_stub(_OrderSide.BUY, long=True)
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == []


def test_source_signal_exit_closes_reduce_only():
    stub, calls, _ = _stop_stub(short=True)
    stub._update = lambda bar: (None, False, True)
    _Strategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("close", _INSTRUMENT, True)]


def test_historical_bars_never_trade():
    stub, calls, _ = _stop_stub(long=True, avg_px_open=100.0)
    stub._update = lambda bar: ("SHORT", True, False)
    _Strategy._process_bar(stub, _market_bar(101.0, 50.0, 60.0), allow_orders=False)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
