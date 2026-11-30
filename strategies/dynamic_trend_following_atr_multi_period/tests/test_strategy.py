import ast
import json
import unittest
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_trend_following_atr_multi_period import strategy as strategy_module
from strategies.dynamic_trend_following_atr_multi_period.strategy import (
    DynamicTrendFollowingAtrMultiPeriodStrategy,
    DynamicTrendFollowingAtrMultiPeriodStrategyConfig,
    evaluate_signals,
)


PACKAGE_DIR = Path(__file__).parents[1]
PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DynamicTrendFollowingAtrMultiPeriodStrategy
CONFIG_CLS = DynamicTrendFollowingAtrMultiPeriodStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-trend-following-atr-multi-period"
LEGACY_NOTIONAL = 1 * 63924.6 / 100000.0
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class DynamicTrendFollowingAtrMultiPeriodTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicTrendFollowingAtrMultiPeriodStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            key_value=9,
            atr_period=3,
            use_heikin_ashi=False,
            warmup_days=4,
        )

        self.assertEqual(config.key_value, 9)
        self.assertEqual(config.atr_period, 3)
        self.assertFalse(config.use_heikin_ashi)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text(encoding="utf-8"))
        values = document["strategy"]
        config = DynamicTrendFollowingAtrMultiPeriodStrategyConfig(**values)

        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.key_value, 0)
        self.assertGreater(config.atr_period, 0)
        self.assertGreaterEqual(config.warmup_days, config.atr_period + 1)
        self.assertEqual(document["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_default_signal_sequence_flips_short_then_long(self) -> None:
        closes = [100.0, 100.0, 100.0, 50.0, 300.0]
        opens = closes.copy()
        highs = [value + 1.0 for value in closes]
        lows = [value - 1.0 for value in closes]

        signals = evaluate_signals(
            opens,
            highs,
            lows,
            closes,
            key_value=9.0,
            atr_period=3,
            use_heikin_ashi=False,
        )

        self.assertEqual(signals[3][:2], (False, True))
        self.assertEqual(signals[4][:2], (True, False))

    def test_heikin_ashi_option_uses_ohlc_average_as_source(self) -> None:
        opens = [100.0, 100.0, 100.0, 100.0]
        highs = [102.0, 102.0, 102.0, 302.0]
        lows = [98.0, 98.0, 98.0, 98.0]
        closes = [100.0, 100.0, 100.0, 100.0]

        regular = evaluate_signals(
            opens,
            highs,
            lows,
            closes,
            key_value=0.1,
            atr_period=3,
            use_heikin_ashi=False,
        )
        heikin_ashi = evaluate_signals(
            opens,
            highs,
            lows,
            closes,
            key_value=0.1,
            atr_period=3,
            use_heikin_ashi=True,
        )

        self.assertNotEqual(regular[-1][2], heikin_ashi[-1][2])

    def test_discovery_resolves_package_exports(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_trend_following_atr_multi_period",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, DynamicTrendFollowingAtrMultiPeriodStrategyConfig)
        self.assertIs(descriptor.strategy_cls, DynamicTrendFollowingAtrMultiPeriodStrategy)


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


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close=None):
    close = (high + low) / 2 if close is None else close
    return SimpleNamespace(
        bar_type=BAR,
        open=SimpleNamespace(as_double=lambda: close),
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(monkeypatch, *, long=False, short=False, pending=False, signal=(False, False),
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    monkeypatch.setattr(strategy_module, "evaluate_signals",
                        lambda *a, **k: [(signal[0], signal[1], None)])
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, atr_period=1, key_value=6,
                               use_heikin_ashi=False, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bars=deque([_market_bar(101.0, 99.0)], maxlen=10),
        _exit_pending=False, _deferred_entry=None,
        stop_loss_hit=Strategy.stop_loss_hit,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_average_entry", "_latch_exit", "_is_flat", "_flip_or_enter"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_stop_loss_boundary_uses_scaled_average_fill():
    assert Strategy.stop_loss_hit(long=True, high=101.0, low=90.0, average_entry=100.0,
                                  stop_loss_pct=10.0)
    assert not Strategy.stop_loss_hit(long=True, high=101.0, low=90.01, average_entry=100.0,
                                      stop_loss_pct=10.0)
    assert Strategy.stop_loss_hit(long=False, high=110.0, low=99.0, average_entry=100.0,
                                  stop_loss_pct=10.0)


def test_flip_closes_first_and_opens_only_after_position_closed(monkeypatch):
    stub, calls, state = _bar_stub(monkeypatch, short=True, signal=(True, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_flip_not_opened_while_still_exposed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, signal=(False, True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_directly(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, signal=(False, True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_stop_latches_reduce_only_and_blocks_entry(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, signal=(False, True))
    Strategy.on_bar(stub, _market_bar(99.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_net_position_without_strategy_record_is_closed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, pending=True, signal=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
