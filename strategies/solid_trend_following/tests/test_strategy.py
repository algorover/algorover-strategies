from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.solid_trend_following import SolidTrendFollowingStrategy
from strategies.solid_trend_following import SolidTrendFollowingStrategyConfig
from strategies.solid_trend_following.strategy import PineEma
from strategies.solid_trend_following.strategy import SolidTrendSignal
from strategies.solid_trend_following.strategy import risk_fraction


class SourceBehaviorTest(unittest.TestCase):
    def test_source_defaults_are_constructible(self) -> None:
        config = SolidTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            baseline_length=30,
            baseline_channel_multiplier=0.2,
            rsi_period=6,
            rsi_smoothing=5,
            qqe_factor=3.0,
            qqe_threshold=3.0,
            qqe_bollinger_length=50,
            qqe_bollinger_multiplier=0.35,
            rsi2_period=6,
            rsi2_smoothing=5,
            qqe2_factor=1.61,
            wae_sensitivity=150.0,
            wae_fast_length=20,
            wae_slow_length=40,
            wae_channel_length=20,
            wae_stdev_multiplier=2.0,
            stop_atr_period=14,
            stop_atr_multiplier=3.0,
            reward_ratio=1.5,
            take_profit_percent=50.0,
            risk_per_trade_percent=3.0,
        )
        self.assertEqual(config.baseline_length, 30)
        self.assertEqual(config.qqe_factor, 3.0)
        self.assertEqual(config.wae_sensitivity, 150.0)
        self.assertEqual(config.stop_atr_multiplier, 3.0)
        self.assertEqual(config.reward_ratio, 1.5)
        self.assertEqual(config.take_profit_percent, 50.0)
        self.assertEqual(config.risk_per_trade_percent, 3.0)

    def test_ema_uses_simple_average_seed(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(6.0), 3.0)
        self.assertEqual(ema.update(7.0), 5.0)

    def test_risk_fraction_matches_source_cap_and_ratio(self) -> None:
        self.assertAlmostEqual(risk_fraction(3.0, 100.0, 94.0), 0.5)
        self.assertEqual(risk_fraction(3.0, 100.0, 99.0), 1.0)

    def test_signal_helper_preserves_both_directions(self) -> None:
        signal = SolidTrendSignal(
            baseline_length=3,
            rsi_period=2,
            rsi_smoothing=1,
            qqe_factor=1.0,
            bollinger_length=2,
            bollinger_multiplier=0.1,
            rsi2_period=2,
            rsi2_smoothing=1,
            qqe_threshold=3.0,
            wae_sensitivity=150.0,
            wae_fast_length=2,
            wae_slow_length=3,
        )
        closes = [
            100.0,
            99.0,
            98.0,
            99.0,
            101.0,
            104.0,
            108.0,
            112.0,
            109.0,
            105.0,
            100.0,
            94.0,
            89.0,
            85.0,
            88.0,
            93.0,
            99.0,
            106.0,
        ]
        decisions = [signal.update(close) for close in closes]
        self.assertTrue(any(item.open_long for item in decisions))
        self.assertTrue(any(item.open_short for item in decisions))
        self.assertTrue(any(item.close_long for item in decisions))
        self.assertTrue(any(item.close_short for item in decisions))


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = SolidTrendFollowingStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            payload["backtest"]["venues"]["BINANCE"]["starting_balance"],
            config.initial_capital,
        )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.solid_trend_following as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [SolidTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [SolidTrendFollowingStrategy])

    def test_local_discovery_resolves_package(self) -> None:
        self.assertIsNotNone(
            resolve_strategy(
                "solid_trend_following",
                strategies_root=Path(__file__).resolve().parents[2],
            )
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.solid_trend_following import strategy as _module
from strategies.solid_trend_following.strategy import SolidTrendFollowingStrategy as _Strategy
from strategies.solid_trend_following.strategy import SolidTrendFollowingStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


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
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "solid-trend-following"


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


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_atr_multiplier': 0.05},
    {'take_profit_percent': 150.0},
])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_atr_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- risk multiplier, reversal, ATR stop, restart and latch behaviour ----------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.solid_trend_following.strategy import SignalDecision as _Decision

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, pending=False, decision=None, stop=None, tp=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "decision": decision or _Decision(),
            "positions": [_NS(quantity=_NS(as_double=lambda: 2.0))] if long or short else []}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_atr_multiplier=3.0,
                   risk_per_trade_percent=3.0, reward_ratio=1.5, take_profit_percent=50.0,
                   trade_start_ns=1),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        atr=_NS(update=lambda h, l, c: 2.0),
        signal=_NS(update=lambda c: live["decision"]),
        _exit_pending=False, _deferred_entry=None, _size_multiplier=1.0,
        _stop_price=stop, _take_profit_price=tp, _partial_taken=False,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_market=lambda side, qty, reduce_only=False: calls.append(("market", side, qty, reduce_only)),
        _open=lambda side, close, atr: calls.append(("open", side, close, atr)),
    )
    for name in ("_latch_exit", "_is_flat", "_close_position", "_apply_risk_exit",
                 "_reverse_or_open"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_risk_multiplier_is_bounded_and_passed_to_shared_sizing(capsys):
    seen = []

    def fake_qty(self, price):
        seen.append((price, self._size_multiplier))
        return None

    stub = _NS(config=_NS(instrument_id=_INSTR, stop_atr_multiplier=3.0, risk_per_trade_percent=3.0),
               cancel_all_orders=lambda i: None, _size_multiplier=1.0)
    stub._qty = _MethodType(fake_qty, stub)
    _Strategy._open(stub, _Side.BUY, 100.0, 2.0)  # stop distance 6% -> multiplier 0.5
    _Strategy._open(stub, _Side.BUY, 100.0, 0.5)  # stop distance 1.5% -> capped at 1
    assert seen == [(100.0, pytest.approx(0.5)), (100.0, 1.0)]
    assert stub._size_multiplier == 1.0
    one = _size(_sizing_stub())
    _event(capsys)
    half = _NS(**vars(_sizing_stub()), _size_multiplier=0.5)
    assert float(_size(half)) == pytest.approx(float(one) / 2, abs=0.01)


def test_flat_signal_opens_directly():
    stub, calls, _ = _stub(decision=_Decision(open_long=True))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("open", _Side.BUY, 100.0, 2.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, decision=_Decision(open_long=True), stop=110.0, tp=90.0)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0, 2.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not [c for c in calls if c[0] == "open"]
    live.update(short=False, positions=[])
    stub._deferred_entry = (_Side.BUY, 100.0, 2.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("open", _Side.BUY, 100.0, 2.0)


def test_atr_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, stop=95.0, tp=120.0, decision=_Decision(open_short=True))
    _Strategy._process_bar(stub, _mbar(low=95.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True, decision=_Decision(open_long=True))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "open"]
    live["pending"] = False
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not stub._exit_pending and calls[-1] == ("open", _Side.BUY, 100.0, 2.0)


def test_partial_take_profit_is_reduce_only_from_actual_position():
    stub, calls, _ = _stub(long=True, stop=90.0, tp=101.0)
    _Strategy._process_bar(stub, _mbar(high=101.0), allow_orders=True)
    assert calls == [("market", _Side.SELL, 1.0, True)]


def test_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _stub(long=True)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=90.0, tp=110.0)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
