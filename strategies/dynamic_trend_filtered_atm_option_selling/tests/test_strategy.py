from __future__ import annotations

from datetime import datetime
from datetime import timezone
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import unittest

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_trend_filtered_atm_option_selling import strategy as strategy_module
from strategies.dynamic_trend_filtered_atm_option_selling.strategy import DynamicTrendFilteredAtmOptionSelling

from strategies.dynamic_trend_filtered_atm_option_selling.strategy import DynamicTrendFilteredAtmOptionSellingConfig
from strategies.dynamic_trend_filtered_atm_option_selling.strategy import DynamicTrendSignal
from strategies.dynamic_trend_filtered_atm_option_selling.strategy import is_market_close_exit
from strategies.dynamic_trend_filtered_atm_option_selling.strategy import short_exit_reason

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DynamicTrendFilteredAtmOptionSelling
CONFIG_CLS = DynamicTrendFilteredAtmOptionSellingConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-trend-filtered-atm-option-selling"
LEGACY_NOTIONAL = 375.0 * 1860.175 / 100000.0
STOP_PARAM = "stop_loss_ticks"
INVALID = [
    {"order_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_ticks": 0},
]


class DynamicTrendSignalTest(unittest.TestCase):
    def test_source_defaults_are_accepted_explicitly(self) -> None:
        signal = DynamicTrendSignal(
            fast_ema_period=9,
            slow_ema_period=15,
            fast_sma_period=50,
            slow_sma_period=80,
            rsi_period=14,
            rsi_threshold=50.0,
        )
        for close in range(1, 81):
            self.assertIsNone(signal.update(float(close)))

    def test_both_labels_preserve_short_entry_direction(self) -> None:
        signal = DynamicTrendSignal(
            fast_ema_period=2,
            slow_ema_period=3,
            fast_sma_period=2,
            slow_sma_period=3,
            rsi_period=2,
            rsi_threshold=50.0,
        )
        down_labels = [signal.update(close) for close in [3.0, 4.0, 5.0, 2.0]]
        self.assertEqual(down_labels[-1], "SELL_CALL")

        signal = DynamicTrendSignal(
            fast_ema_period=2,
            slow_ema_period=3,
            fast_sma_period=2,
            slow_sma_period=3,
            rsi_period=2,
            rsi_threshold=50.0,
        )
        up_labels = [signal.update(close) for close in [5.0, 4.0, 3.0, 6.0]]
        self.assertEqual(up_labels[-1], "SELL_PUT")

    def test_period_order_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            DynamicTrendSignal(
                fast_ema_period=15,
                slow_ema_period=9,
                fast_sma_period=50,
                slow_sma_period=80,
                rsi_period=14,
                rsi_threshold=50.0,
            )


class ExitBehaviorTest(unittest.TestCase):
    def test_market_close_requires_exact_source_time(self) -> None:
        exit_time = datetime(2026, 8, 19, 15, 24, tzinfo=timezone.utc)
        self.assertTrue(is_market_close_exit(int(exit_time.timestamp() * 1_000_000_000)))
        daily_time = datetime(2026, 8, 19, 0, 0, tzinfo=timezone.utc)
        self.assertFalse(is_market_close_exit(int(daily_time.timestamp() * 1_000_000_000)))

    def test_short_stop_and_target_use_source_intrabar_path(self) -> None:
        self.assertEqual(
            short_exit_reason(
                open_price=100.0,
                high=106.0,
                low=94.0,
                stop_price=105.0,
                target_price=95.0,
            ),
            "TARGET",
        )
        self.assertEqual(
            short_exit_reason(
                open_price=104.0,
                high=106.0,
                low=94.0,
                stop_price=105.0,
                target_price=95.0,
            ),
            "STOP",
        )


class RecommendedPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicTrendFilteredAtmOptionSellingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertLess(config.fast_sma_period, config.slow_sma_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_sma_period)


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


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
DAY_TS = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _market_bar(high, low, close=None, open_=None):
    close = (high + low) / 2 if close is None else close
    open_ = close if open_ is None else open_
    return SimpleNamespace(
        bar_type=BAR, ts_event=DAY_TS,
        open=SimpleNamespace(as_double=lambda: open_),
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(*, long=False, short=False, pending=False, signal=None, levels=(None, None),
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_ticks=500, take_profit_ticks=500),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        signal=SimpleNamespace(update=lambda close: signal),
        _exit_pending=False, stop_price=levels[0], target_price=levels[1],
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_short=lambda close: calls.append(("enter", OrderSide.SELL, close)),
    )
    for name in ("_average_entry", "_latch_exit", "_set_levels", "_protective_exit_touched"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_enters_short():
    stub, calls, _ = _bar_stub(signal="SELL_CALL")
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_no_entry_while_short_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal="SELL_PUT", levels=(105.0, 95.0))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signal="SELL_PUT")
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_latches_reduce_only_and_blocks_entry():
    stub, calls, _ = _bar_stub(short=True, signal="SELL_CALL", levels=(105.0, 95.0))
    Strategy.on_bar(stub, _market_bar(105.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_levels_rebuilt_from_average_entry_after_restart():
    stub, calls, _ = _bar_stub(short=True)
    Strategy.on_bar(stub, _market_bar(104.0, 99.0))
    assert calls == [] and stub.stop_price == pytest.approx(105.0)
    Strategy.on_bar(stub, _market_bar(105.5, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_unexpected_long_or_unrecorded_position_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal="SELL_CALL")
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)
