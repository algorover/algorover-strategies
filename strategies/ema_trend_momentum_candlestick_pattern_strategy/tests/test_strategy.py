from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_trend_momentum_candlestick_pattern_strategy.strategy import (
    EmaTrendMomentumCandlestickPatternStrategy,
)
from strategies.ema_trend_momentum_candlestick_pattern_strategy.strategy import (
    EmaTrendMomentumCandlestickPatternStrategyConfig,
)
from strategies.ema_trend_momentum_candlestick_pattern_strategy.strategy import _SignalState


class StrategyTests(unittest.TestCase):
    def test_source_defaults_and_strategy_construct(self) -> None:
        config = EmaTrendMomentumCandlestickPatternStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )

        strategy = EmaTrendMomentumCandlestickPatternStrategy(config)

        self.assertEqual(config.ema_length, 50)
        self.assertEqual(config.ao_short_length, 5)
        self.assertEqual(config.ao_long_length, 34)
        self.assertEqual(config.stop_loss_pct, 2.0)
        self.assertEqual(config.warmup_days, 50)
        self.assertIsNotNone(strategy)

    def test_signal_preserves_strict_pattern_trend_and_momentum(self) -> None:
        state = _SignalState(ema_length=2, ao_short_length=1, ao_long_length=2)
        state.update(open_=10.0, high=11.0, low=8.0, close=9.0)
        values = state.update(open_=8.5, high=13.0, low=8.0, close=12.0)

        self.assertTrue(values.bullish_pattern)
        self.assertEqual(values.ema, 10.5)
        self.assertEqual(values.awesome, 5.0)
        self.assertTrue(
            EmaTrendMomentumCandlestickPatternStrategy._is_long_signal(values)
        )

    def test_pattern_requires_close_above_previous_high(self) -> None:
        state = _SignalState(ema_length=2, ao_short_length=1, ao_long_length=2)
        state.update(open_=10.0, high=11.0, low=8.0, close=9.0)
        values = state.update(open_=8.5, high=11.0, low=8.0, close=11.0)

        self.assertFalse(values.bullish_pattern)
        self.assertFalse(
            EmaTrendMomentumCandlestickPatternStrategy._is_long_signal(values)
        )

    def test_awesome_uses_high_short_sma_minus_low_long_sma(self) -> None:
        state = _SignalState(ema_length=2, ao_short_length=2, ao_long_length=3)
        state.update(open_=8.0, high=10.0, low=4.0, close=8.0)
        state.update(open_=9.0, high=12.0, low=6.0, close=10.0)
        values = state.update(open_=10.0, high=14.0, low=8.0, close=12.0)

        self.assertEqual(values.awesome, 7.0)

    def test_stop_is_percentage_below_signal_close(self) -> None:
        self.assertEqual(
            EmaTrendMomentumCandlestickPatternStrategy._stop_level(100.0, 2.0),
            98.0,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _V3BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId  # noqa: E402

from strategies.ema_trend_momentum_candlestick_pattern_strategy import strategy as strategy_module  # noqa: E402

BarType = _V3BarType
InstrumentId = _V3InstrumentId
PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.EmaTrendMomentumCandlestickPatternStrategy
CONFIG_CLS = strategy_module.EmaTrendMomentumCandlestickPatternStrategyConfig
from strategies.ema_trend_momentum_candlestick_pattern_strategy.strategy import _SignalValues  # noqa: E402

SIZE_METHOD = "_qty"
SLUG = "ema-trend-momentum-candlestick-pattern-strategy"
LEGACY_NOTIONAL = 0.00075065
INVALID = [{"order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
SIGNAL = _SignalValues(close=100.0, ema=90.0, awesome=1.0, bullish_pattern=True)
QUIET = _SignalValues(close=100.0, ema=90.0, awesome=1.0, bullish_pattern=False)


def _market_bar(low):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low))


def _stub(*, long=False, short=False, pending=False, values=QUIET, anchor=None, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if open_positions is None else open_positions),
        _exit_pending=False, _stop_anchor=anchor,
        _update=lambda bar: values, _is_long_signal=Strategy._is_long_signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_latch_exit", "_stop_touched", "_rebuild_stop_if_missing"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_entry_anchors_stop_on_signal_close_and_signal_while_long_reanchors():
    stub, calls = _stub(values=SIGNAL)
    Strategy.on_bar(stub, _market_bar(99.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._stop_anchor == 100.0
    stub, calls = _stub(long=True, values=SIGNAL, anchor=95.0)
    Strategy.on_bar(stub, _market_bar(99.0))
    assert calls == [] and stub._stop_anchor == 100.0


def test_exact_stop_touch_latches_reduce_only():
    stub, calls = _stub(long=True, anchor=100.0)
    Strategy.on_bar(stub, _market_bar(98.01))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_anchor is None


def test_restart_rebuilds_stop_from_average_fill():
    stub, calls = _stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(99.0))
    assert calls == [] and stub._stop_anchor == 100.0
    Strategy.on_bar(stub, _market_bar(97.9))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_record_or_unexpected_short_is_closed():
    stub, calls = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls = _stub(short=True)
    Strategy.on_bar(stub, _market_bar(99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _stub(pending=True, values=SIGNAL)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(99.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_fixed_quantity_mapping_meets_venue_minimum():
    cfg = _preset()["strategy"]
    per_order = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert per_order == pytest.approx(75.065)
    # Binance SOLUSDT perpetual rules from the replay catalog: min_quantity 0.01, min_notional 5 USDT.
    assert per_order >= 5.0 and per_order / 75.065 >= 0.01


if __name__ == "__main__":
    unittest.main()
