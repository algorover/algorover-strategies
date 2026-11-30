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

from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy import (
    IntradaySingleCandleIndicatorComboShortTermTradingConfig,
)
from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy import (
    IntradaySingleCandleIndicatorComboShortTermTradingStrategy,
)
from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy.strategy import (
    DailySignalInputs,
)
from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy.strategy import (
    desired_order_side,
)
from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy.strategy import source_signals
from strategies.intraday_single_candle_indicator_combo_short_term_trading_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
C = IntradaySingleCandleIndicatorComboShortTermTradingStrategy


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = IntradaySingleCandleIndicatorComboShortTermTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            stochastic_length=14,
            smooth_k=3,
            smooth_d=3,
            warmup_days=45,
        )
        strategy = IntradaySingleCandleIndicatorComboShortTermTradingStrategy(config)
        self.assertEqual(strategy.config.stochastic_length, 14)
        self.assertEqual(strategy.config.smooth_k, 3)
        self.assertEqual(strategy.config.smooth_d, 3)
        self.assertEqual(len(strategy.macd_bar_types), 3)

    def test_short_signal_requires_the_complete_source_conjunction(self):
        values = DailySignalInputs(
            macd_5=-2.0,
            previous_macd_5=-1.0,
            macd_15=-3.0,
            previous_macd_15=-2.0,
            macd_60=-4.0,
            previous_macd_60=-4.0,
            rsi=39.0,
            adx=12.0,
            stochastic_k=20.0,
            stochastic_d=25.0,
            lower_band=90.0,
            previous_lower_band=91.0,
            close=95.0,
            ema_5=100.0,
        )
        self.assertEqual(source_signals(values), (True, False))
        self.assertEqual(desired_order_side(*source_signals(values)), OrderSide.SELL)

        changed = DailySignalInputs(**{**values.__dict__, "rsi": 40.0})
        self.assertEqual(source_signals(changed), (False, False))

    def test_later_long_entry_has_priority_when_both_conditions_are_true(self):
        self.assertEqual(desired_order_side(True, True), OrderSide.BUY)
        self.assertEqual(desired_order_side(False, True), OrderSide.BUY)
        self.assertIsNone(desired_order_side(False, False))

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = IntradaySingleCandleIndicatorComboShortTermTradingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        markets = preset["backtest"]["markets"]
        self.assertEqual(str(config.instrument_id), markets[0]["instrument_id"])
        self.assertEqual(str(config.bar_type), markets[0]["bar_type"])
        self.assertTrue(all(market["instrument_id"] == str(config.instrument_id) for market in markets))
        self.assertTrue(all(market["venue"] == config.instrument_id.venue.value for market in markets))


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
        result = C._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, side=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR, macd_bar_types={},
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=15.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance_daily=lambda bar: side,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_process_bar"):
        setattr(stub, name, MethodType(getattr(C, name), stub))
    return stub, calls, state


def _on_bar(stub, bar):
    C.on_bar(stub, bar)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side=OrderSide.BUY)
    _on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    _on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, side=OrderSide.SELL)
    _on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    C.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_short_signal_enters_short():
    stub, calls, _ = _bar_stub(side=OrderSide.SELL)
    _on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    assert calls == [("enter", OrderSide.SELL, 99.0)]


def test_long_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _on_bar(stub, _market_bar(101.0, 85.1, 90.0))
    assert calls == []
    stub._advance_daily = lambda bar: OrderSide.SELL
    _on_bar(stub, _market_bar(101.0, 85.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _on_bar(stub, _market_bar(114.9, 99.0, 105.0))
    assert calls == []
    _on_bar(stub, _market_bar(115.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=60.0)
    _on_bar(stub, _market_bar(61.0, 51.1, 55.0))
    assert calls == []
    _on_bar(stub, _market_bar(61.0, 51.0, 55.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IntradaySingleCandleIndicatorComboShortTermTradingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.002},
    {"order_fraction": 1.2, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        C(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = C(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 HYPE at the median HYPEUSDT daily close 61.133 (2026-05-22..2026-08-20).
    assert strategy.config.initial_capital * strategy.config.order_fraction == pytest.approx(61.133, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["taxonomy"]["directionality"] == "long_short"
