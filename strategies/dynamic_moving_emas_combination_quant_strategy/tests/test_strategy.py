import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_moving_emas_combination_quant_strategy import (
    DynamicMovingEmasCombinationQuantStrategy,
    DynamicMovingEmasCombinationQuantStrategyConfig,
)
from strategies.dynamic_moving_emas_combination_quant_strategy import strategy as strategy_module
from strategies.dynamic_moving_emas_combination_quant_strategy.strategy import (
    EmaStackSignals,
    evaluate_ema_stack_signals,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DynamicMovingEmasCombinationQuantStrategy
CONFIG_CLS = DynamicMovingEmasCombinationQuantStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-moving-emas-combination-quant-strategy"
LEGACY_NOTIONAL = 0.3
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMovingEmasCombinationQuantStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            length_1=3,
            length_2=15,
            length_3=19,
            length_4=50,
            length_5=100,
            length_6=150,
            length_7=171,
            length_8=172,
        )

        strategy = DynamicMovingEmasCombinationQuantStrategy(config)

        self.assertEqual(strategy._periods, (3, 15, 19, 50, 100, 150, 171, 172))

    def test_breakout_entry_directions_match_source(self) -> None:
        long_signals = evaluate_ema_stack_signals(
            close=120.0,
            high=121.0,
            low=119.0,
            prior_highs=(90.0, 95.0, 100.0, 105.0, 110.0, 115.0),
            prior_lows=(80.0, 81.0, 82.0, 83.0, 84.0, 85.0),
            current_emas=(119.0, 118.0, 117.0, 116.0, 115.0, 114.0, 113.0, 112.0),
            previous_emas=None,
        )
        short_signals = evaluate_ema_stack_signals(
            close=100.0,
            high=101.0,
            low=99.0,
            prior_highs=(140.0, 139.0, 138.0, 137.0, 136.0, 135.0),
            prior_lows=(130.0, 125.0, 120.0, 115.0, 110.0, 105.0),
            current_emas=(101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0),
            previous_emas=None,
        )

        self.assertTrue(long_signals.long_entry)
        self.assertFalse(long_signals.short_entry)
        self.assertTrue(short_signals.short_entry)
        self.assertFalse(short_signals.long_entry)

    def test_four_fast_ema_cross_exits_match_source(self) -> None:
        long_exit_signals = evaluate_ema_stack_signals(
            close=105.0,
            high=96.0,
            low=90.0,
            prior_highs=(80.0, 81.0, 82.0, 83.0, 84.0, 95.0),
            prior_lows=(120.0, 119.0, 118.0, 117.0, 116.0, 115.0),
            current_emas=(100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0, 93.0),
            previous_emas=(101.0, 100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0),
        )
        short_exit_signals = evaluate_ema_stack_signals(
            close=95.0,
            high=110.0,
            low=94.0,
            prior_highs=(80.0, 81.0, 82.0, 83.0, 84.0, 85.0),
            prior_lows=(120.0, 119.0, 118.0, 117.0, 116.0, 115.0),
            current_emas=(100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0),
            previous_emas=(99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0),
        )

        self.assertTrue(long_exit_signals.long_exit)
        self.assertTrue(short_exit_signals.short_exit)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_values.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_values.pop("bar_type"))

        config = DynamicMovingEmasCombinationQuantStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_values,
        )
        periods = [
            config.length_1,
            config.length_2,
            config.length_3,
            config.length_4,
            config.length_5,
            config.length_6,
            config.length_7,
            config.length_8,
        ]

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, max(periods))
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertIsNotNone(resolve_strategy(
            "dynamic_moving_emas_combination_quant_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        ))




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


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _signals(long_entry=False, short_entry=False, long_exit=False, short_exit=False):
    return EmaStackSignals(long_entry=long_entry, short_entry=short_entry,
                           long_exit=long_exit, short_exit=short_exit)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals if signals is not None else _signals(),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse_or_enter", "_flatten"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=_signals(short_entry=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=_signals(long_entry=True))
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=_signals(short_entry=True))
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=_signals(short_entry=True))
    Strategy.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    state2["pending"] = True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_source_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=_signals(long_exit=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_suppresses_reversal_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, signals=_signals(long_entry=True))
    Strategy.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0, signals=_signals(long_entry=True))
    Strategy.on_bar(stub2, _market_bar(105.0, 99.0, 104.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=_signals(long_entry=True))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_entry_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=_signals(long_entry=True))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
