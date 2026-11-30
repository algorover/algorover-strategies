from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_multi_indicator_trend_momentum.strategy import DynamicMultiIndicatorTrendMomentumConfig
from strategies.dynamic_multi_indicator_trend_momentum.strategy import PineAtr
from strategies.dynamic_multi_indicator_trend_momentum.strategy import PineEma
from strategies.dynamic_multi_indicator_trend_momentum.strategy import PineRsi
from strategies.dynamic_multi_indicator_trend_momentum.strategy import long_exit_levels
from strategies.dynamic_multi_indicator_trend_momentum.strategy import trend_momentum_signal


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_first_value_seed_and_standard_alpha(self) -> None:
        ema = PineEma(3)
        ema.update(10.0)
        self.assertEqual(ema.value, 10.0)
        ema.update(14.0)
        self.assertEqual(ema.value, 12.0)

    def test_rsi_uses_fourteen_source_changes(self) -> None:
        rsi = PineRsi(14)
        for close in range(1, 15):
            rsi.update(float(close))
        self.assertFalse(rsi.initialized)
        rsi.update(15.0)
        self.assertEqual(rsi.value, 100.0)

    def test_atr_seeds_with_true_range_average(self) -> None:
        atr = PineAtr(2)
        atr.update(11.0, 9.0, 10.0)
        self.assertFalse(atr.initialized)
        atr.update(13.0, 10.0, 12.0)
        self.assertEqual(atr.value, 2.5)


class SourceBehaviorTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMultiIndicatorTrendMomentumConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ema_fast_length=20,
            ema_slow_length=50,
            ema_trend_length=200,
            atr_length=14,
            risk_reward_ratio=2.0,
            atr_multiplier=1.5,
            rsi_length=14,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            warmup_days=9,
            trade_start_ns=1,
        )
        self.assertEqual(config.ema_fast_length, 20)
        self.assertEqual(config.ema_trend_length, 200)
        self.assertEqual(config.atr_multiplier, 1.5)
        self.assertEqual(config.risk_reward_ratio, 2.0)

    def test_buy_requires_cross_and_all_current_confirmations(self) -> None:
        values = {
            "previous_fast_ema": 99.0,
            "previous_slow_ema": 100.0,
            "fast_ema": 101.0,
            "slow_ema": 100.0,
            "close": 110.0,
            "trend_ema": 105.0,
            "rsi": 56.0,
            "macd": 2.0,
            "macd_signal": 1.0,
        }
        self.assertEqual(trend_momentum_signal(**values), 1)
        self.assertEqual(trend_momentum_signal(**values | {"rsi": 55.0}), 0)
        self.assertEqual(trend_momentum_signal(**values | {"macd": 1.0}), 0)
        self.assertEqual(trend_momentum_signal(**values | {"close": 105.0}), 0)

    def test_sell_marker_is_preserved_as_a_non_entry_signal(self) -> None:
        signal = trend_momentum_signal(
            previous_fast_ema=101.0,
            previous_slow_ema=100.0,
            fast_ema=99.0,
            slow_ema=100.0,
            close=90.0,
            trend_ema=95.0,
            rsi=44.0,
            macd=-2.0,
            macd_signal=-1.0,
        )
        self.assertEqual(signal, -1)

    def test_atr_stop_and_reward_target_match_source_formula(self) -> None:
        self.assertEqual(long_exit_levels(100.0, 4.0, 1.5, 2.0), (94.0, 112.0))


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicMultiIndicatorTrendMomentumConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertLess(config.ema_slow_length, config.ema_trend_length)
        self.assertGreater(config.warmup_days, 0)

    def test_strategy_is_discoverable(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_multi_indicator_trend_momentum", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DynamicMultiIndicatorTrendMomentumConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicMultiIndicatorTrendMomentumStrategy")


import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.dynamic_multi_indicator_trend_momentum import strategy as strategy_module  # noqa: E402
from strategies.dynamic_multi_indicator_trend_momentum.strategy import (  # noqa: E402
    DynamicMultiIndicatorTrendMomentumStrategy,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DynamicMultiIndicatorTrendMomentumStrategy
CONFIG_CLS = DynamicMultiIndicatorTrendMomentumConfig
SIZE_METHOD = "_qty"
SLUG = "dynamic-multi-indicator-trend-momentum"
# Former fixed 1 BTC x median close 63924.6 / 100000 initial capital, rounded to 0.0639 x 10.
LEGACY_NOTIONAL = 10.0 * 0.0639
STOP_PARAM = "atr_multiplier"
INVALID = [
    {"order_fraction": 0.08, "max_total_exposure_fraction": 0.07},
    {"max_total_exposure_fraction": 1.5},
    {"atr_multiplier": 0.05},
]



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


def test_legacy_quantity_maps_to_real_price_fraction():
    assert 0.0639 == pytest.approx(63924.6 / (100000.0 * 10.0), abs=0.0001)


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=10,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


class _Fixed:
    """Indicator stand-in with a constant, already-initialized value."""

    def __init__(self, value):
        self.value = value

    def update(self, *args):
        pass


def _bar_stub(*, long=False, pending=False, signal=0, stop=95.0, target=110.0):
    calls = []
    state = {"long": long, "pending": pending, "signal": signal}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _exit_pending=False, _stop_loss=stop, _take_profit=target,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, trade_start_ns=1,
                               atr_multiplier=1.5, risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        fast_ema=_Fixed(100.0), slow_ema=_Fixed(99.0), trend_ema=_Fixed(90.0), rsi=_Fixed(60.0),
        macd_fast_ema=_Fixed(101.0), macd_slow_ema=_Fixed(100.0), macd_signal_ema=_Fixed(0.5),
        atr=_Fixed(2.0),
        _previous_fast_ema=None, _previous_slow_ema=None,
        _indicators_ready=lambda: True,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_long_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_exit_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, bar, signal=0):
    with patch.object(strategy_module, "trend_momentum_signal", return_value=signal):
        Strategy._process_bar(stub, bar, allow_orders=True)


def test_flat_signal_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub()
    _run(stub, _market_bar(101.0, 99.0, 100.0), signal=1)
    assert calls == [("enter", 100.0)]


def test_long_position_does_not_add():
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(101.0, 99.0, 100.0), signal=1)
    assert calls == []


def test_stop_breach_cancels_and_closes_reduce_only_then_latches():
    stub, calls, state = _bar_stub(long=True, stop=95.0)
    _run(stub, _market_bar(101.0, 95.0, 96.0), signal=1)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    _run(stub, _market_bar(101.0, 99.0, 100.0), signal=1)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _market_bar(101.0, 99.0, 100.0), signal=1)
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, target=110.0)
    _run(stub, _market_bar(110.0, 99.0, 105.0))
    assert ("close", INSTRUMENT, True) in calls


def test_long_without_exit_levels_is_closed():
    stub, calls, _ = _bar_stub(long=True, stop=None, target=None)
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_pending_order_blocks_new_entry():
    stub, calls, _ = _bar_stub(pending=True)
    _run(stub, _market_bar(101.0, 99.0, 100.0), signal=1)
    assert calls == []
