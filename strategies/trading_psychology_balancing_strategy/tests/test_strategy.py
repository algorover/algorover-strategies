import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trading_psychology_balancing_strategy import TradingPsychologyBalancingStrategy
from strategies.trading_psychology_balancing_strategy import TradingPsychologyBalancingStrategyConfig
from strategies.trading_psychology_balancing_strategy.strategy import _EntryDecision
from strategies.trading_psychology_balancing_strategy.strategy import _ExponentialMovingAverage
from strategies.trading_psychology_balancing_strategy.strategy import _ParabolicSar
from strategies.trading_psychology_balancing_strategy.strategy import _SqueezeOscillator
from strategies.trading_psychology_balancing_strategy.strategy import _crosses_above
from strategies.trading_psychology_balancing_strategy.strategy import _crosses_below
from strategies.trading_psychology_balancing_strategy.strategy import _entry_decision
from strategies.trading_psychology_balancing_strategy.strategy import _linear_regression_endpoint


class IndicatorTests(unittest.TestCase):
    def test_ema_and_psar_initialize_from_source_defaults(self):
        ema = _ExponentialMovingAverage(3)
        self.assertEqual([ema.update(value) for value in (10.0, 12.0, 14.0)], [10.0, 11.0, 12.5])
        self.assertTrue(ema.initialized)

        sar = _ParabolicSar(0.02, 0.02, 0.2)
        self.assertIsNone(sar.update(11.0, 9.0, 10.0))
        self.assertEqual(sar.update(12.0, 10.0, 11.0), 9.0)

    def test_squeeze_oscillator_matches_linear_regression_endpoint(self):
        oscillator = _SqueezeOscillator(3)
        self.assertIsNone(oscillator.update(11.0, 9.0, 10.0))
        self.assertIsNone(oscillator.update(12.0, 10.0, 11.0))
        value = oscillator.update(14.0, 11.0, 13.0)
        midpoint = (14.0 + 9.0) / 2.0
        average = (10.0 + 11.0 + 13.0) / 3.0
        expected = _linear_regression_endpoint([item - (midpoint + average) / 2.0 for item in (10.0, 11.0, 13.0)])
        self.assertAlmostEqual(value, expected)


class SignalAndRiskTests(unittest.TestCase):
    def test_cross_helpers_preserve_strict_current_bar_semantics(self):
        self.assertTrue(_crosses_above(9.0, 10.0, 11.0, 10.5))
        self.assertFalse(_crosses_above(11.0, 10.0, 12.0, 10.5))
        self.assertTrue(_crosses_below(11.0, 10.0, 9.0, 9.5))
        self.assertFalse(_crosses_below(9.0, 10.0, 8.0, 9.5))

    def test_long_entry_uses_backup_stop_at_lookback_low(self):
        decision = _entry_decision(OrderSide.BUY, 100.0, 101.0, 95.0, 110.0, 95.0, 0.98, 0.98, 1.125)
        self.assertEqual(decision, _EntryDecision(OrderSide.BUY, 98.98, 101.1475))

    def test_short_entry_uses_regular_high_stop_and_risk_reward_target(self):
        decision = _entry_decision(OrderSide.SELL, 100.0, 101.0, 96.0, 105.0, 90.0, 0.98, 0.98, 1.125)
        self.assertAlmostEqual(decision.stop_price, 107.1)
        expected_target = 100.0 * (1.0 - (1.0 - 100.0 / 107.1) * 1.125)
        self.assertAlmostEqual(decision.take_profit_price, expected_target)


class PackageTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self):
        config = TradingPsychologyBalancingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            high_low_stop_multiplier=0.98,
            high_low_stop_backup_multiplier=0.98,
            high_low_lookback=20,
            risk_reward_ratio=1.125,
            ema_length=100,
            ttm_length=20,
            psar_start=0.02,
            psar_increment=0.02,
            psar_maximum=0.2,
        )
        strategy = TradingPsychologyBalancingStrategy(config)
        self.assertEqual(config.ema_length, 100)
        self.assertEqual(config.ttm_length, 20)
        self.assertEqual(config.high_low_lookback, 20)
        self.assertIsInstance(strategy, TradingPsychologyBalancingStrategy)

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        strategy_payload["instrument_id"] = InstrumentId.from_str(strategy_payload["instrument_id"])
        strategy_payload["bar_type"] = BarType.from_str(strategy_payload["bar_type"])
        config = TradingPsychologyBalancingStrategyConfig(**strategy_payload)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.ema_length))
        self.assertIsInstance(TradingPsychologyBalancingStrategy(config), TradingPsychologyBalancingStrategy)

    def test_marketplace_declares_a_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trading_psychology_balancing_strategy import strategy as _module
from strategies.trading_psychology_balancing_strategy.strategy import TradingPsychologyBalancingStrategy as _Strategy
from strategies.trading_psychology_balancing_strategy.strategy import TradingPsychologyBalancingStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTR = "X-PERP.BINANCE"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    stub = _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    return stub


_PRICE = 100.0


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, _PRICE)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=_PRICE)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (_PRICE * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "trading-psychology-balancing-strategy"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage == 1.0
    # 1 BTC x median BTCUSDT close 63939.3 (2026-05-22..2026-08-20) / 100000.
    assert strategy.config.order_fraction == pytest.approx(63939.3 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short, id="P-1",
                              quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, **(cfg or {})})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      net_position=lambda i: 1.0 if live["long"] else (-1.0 if live["short"] else 0.0)),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name) and name not in extra:
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]



def _s(signal=None, **kw):
    stub, calls, live = _stub(**kw)
    stub._advance = lambda bar: stub.signal
    stub._previous_close = 100.0
    stub._highs = [101.0]
    stub._lows = [90.0]
    stub._stop_price = None
    stub._take_profit_price = None
    stub._submit_entry = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_should_exit", "_clear_exit_levels"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub.signal = signal
    return stub, calls, live


def _cbar(close, high=None, low=None):
    return _mbar(high=close + 0.1 if high is None else high, low=close - 0.1 if low is None else low, close=close)


def test_flat_signal_enters_and_freezes_levels():
    stub, calls, _ = _s(signal=_Side.BUY)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == pytest.approx(90.0 * 0.98)


def test_rejected_entry_does_not_freeze_levels():
    stub, calls, _ = _s(signal=_Side.SELL)
    stub._submit_entry = lambda side, price: False
    _Strategy.on_bar(stub, _cbar(100.0))
    assert stub._stop_price is None and stub._take_profit_price is None


def test_open_position_does_not_add():
    stub, calls, _ = _s(signal=_Side.BUY, long=True)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_Side.BUY, pending=True)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert not _entries(calls)


def test_source_frozen_stop_cross_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    stub._stop_price, stub._take_profit_price = 99.0, 120.0
    _Strategy.on_bar(stub, _cbar(98.9))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._stop_price is None
    _flat(live)
    live["pending"] = True
    stub.signal = _Side.BUY
    _Strategy.on_bar(stub, _cbar(100.0))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _cbar(100.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_percent_stop_protects_when_frozen_stop_is_above_entry():
    stub, calls, _ = _s(long=True)
    stub._previous_close = 94.0
    stub._stop_price, stub._take_profit_price = 101.0, 99.0  # backup-stop geometry above entry
    _Strategy.on_bar(stub, _cbar(95.1, low=95.01))
    assert calls == []
    _Strategy.on_bar(stub, _cbar(95.1, low=95.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open_for_short():
    stub, calls, _ = _s(short=True, avg=200.0)
    _Strategy.on_bar(stub, _cbar(205.0, high=209.99))
    assert calls == []
    _Strategy.on_bar(stub, _cbar(205.0, high=210.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
