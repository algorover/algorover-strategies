from __future__ import annotations

import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_double_optimization import __all__
from strategies.macd_double_optimization.strategy import MacdDoubleOptimization
from strategies.macd_double_optimization.strategy import MacdDoubleOptimizationConfig
from strategies.macd_double_optimization.strategy import _DirectionalSignal
from strategies.macd_double_optimization.strategy import _MovingAverage
from strategies.macd_double_optimization.strategy import crosses_over
from strategies.macd_double_optimization.strategy import crosses_under
from strategies.macd_double_optimization.strategy import delayed_event
from strategies.macd_double_optimization.strategy import protective_exit_reason


class SourceDefaultTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = MacdDoubleOptimizationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertTrue(config.allow_long and config.allow_short)
        self.assertEqual(
            (config.fast_length_long, config.slow_length_long, config.signal_length_long),
            (13, 19, 9),
        )
        self.assertEqual(
            (config.fast_length_short, config.slow_length_short, config.signal_length_short),
            (11, 20, 9),
        )
        self.assertEqual(config.macd_cross_delay_long, 0)
        self.assertEqual(config.macd_cross_delay_short, 1)
        self.assertFalse(config.use_stop_loss_long or config.use_take_profit_long)
        self.assertTrue(config.use_stop_loss_short and config.use_take_profit_short)
        self.assertEqual((config.stop_loss_short_pct, config.take_profit_short_pct), (21.0, 20.0))


class SignalTest(unittest.TestCase):
    def test_point_crosses_preserve_direction(self) -> None:
        self.assertTrue(crosses_over(-0.1, 0.2, 0.0))
        self.assertTrue(crosses_under(0.1, -0.2, 0.0))
        self.assertFalse(crosses_over(0.2, 0.3, 0.0))

    def test_boolean_delay_uses_prior_bar_event(self) -> None:
        events: deque[bool] = deque([False, True, False], maxlen=3)
        self.assertFalse(delayed_event(events, 0))
        self.assertTrue(delayed_event(events, 1))
        self.assertFalse(delayed_event(deque([True], maxlen=2), 1))

    def test_moving_average_methods_match_basic_values(self) -> None:
        ema = _MovingAverage(3, "EMA")
        self.assertEqual([ema.update(value) for value in [1.0, 2.0, 3.0]], [1.0, 1.5, 2.25])
        sma = _MovingAverage(3, "SMA")
        self.assertEqual([sma.update(value) for value in [1.0, 2.0, 3.0]], [None, None, 2.0])

    def test_source_defaults_generate_both_entry_directions(self) -> None:
        long_signal = _DirectionalSignal(
            fast_period=13,
            slow_period=19,
            signal_period=9,
            oscillator_method="EMA",
            signal_method="EMA",
            cross_point=0.0,
            macd_delay=0,
            signal_must_cross=False,
            signal_delay=0,
            bullish=True,
        )
        short_signal = _DirectionalSignal(
            fast_period=11,
            slow_period=20,
            signal_period=9,
            oscillator_method="EMA",
            signal_method="EMA",
            cross_point=0.0,
            macd_delay=1,
            signal_must_cross=False,
            signal_delay=0,
            bullish=False,
        )
        long_entries: list[int] = []
        short_entries: list[int] = []
        prices = [100.0] * 25 + [101.0, 103.0, 106.0, 110.0] + [108.0, 104.0, 99.0, 94.0, 88.0, 80.0, 70.0]
        for index, price in enumerate(prices):
            long_result = long_signal.update(price)
            short_result = short_signal.update(price)
            if long_result is not None and long_result[0]:
                long_entries.append(index)
            if short_result is not None and short_result[0]:
                short_entries.append(index)
        self.assertTrue(long_entries)
        self.assertTrue(short_entries)
        self.assertGreater(short_entries[0], 29)


class ProtectiveExitTest(unittest.TestCase):
    def test_long_and_short_levels_keep_source_direction(self) -> None:
        self.assertEqual(
            protective_exit_reason(
                "LONG",
                102.0,
                98.9,
                100.0,
                use_stop_loss=True,
                stop_loss_pct=1.0,
                use_take_profit=False,
                take_profit_pct=1.0,
            ),
            "STOP_LOSS",
        )
        self.assertEqual(
            protective_exit_reason(
                "SHORT",
                120.0,
                79.9,
                100.0,
                use_stop_loss=True,
                stop_loss_pct=21.0,
                use_take_profit=True,
                take_profit_pct=20.0,
            ),
            "TAKE_PROFIT",
        )


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["MacdDoubleOptimization", "MacdDoubleOptimizationConfig"])
        self.assertTrue(issubclass(MacdDoubleOptimizationConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdDoubleOptimization, Strategy))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["fast_length_long"], strategy["slow_length_long"])
        self.assertLess(strategy["fast_length_short"], strategy["slow_length_short"])
        MacdDoubleOptimizationConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.macd_double_optimization import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdDoubleOptimization
SLUG = "macd-double-optimization"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.MacdDoubleOptimizationConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.1, 'max_total_exposure_fraction': 0.08},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'stop_loss_long_pct': 0.0},
    {'stop_loss_short_pct': 0.05},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(63924.60, abs=0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_long_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_short_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False, False, False),
              avg_px_open=100.0, open_positions=None, **overrides):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, is_long=long, is_short=short)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT, "bar_type": V3_BAR, **overrides}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signals=lambda bar: signals,
        _has_pending_orders=lambda: pending,
        _position_side=CLS._position_side,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse", "_protective_exit",
                 "_open_position"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close))


LONG_ENTRY = (True, False, False, False)
SHORT_ENTRY = (False, False, True, False)


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=LONG_ENTRY)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG_ENTRY)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_ENTRY)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT_ENTRY)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_mandatory_long_stop_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_ENTRY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 79.01, 80.0))
    assert ("cancel", V3_INSTRUMENT) not in calls
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_ENTRY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 79.0, 80.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_take_profit_and_stop_latch():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(120.99, 81.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(121.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 80.0, 81.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(201.0, 158.01, 160.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(201.0, 158.0, 160.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG_ENTRY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG_ENTRY)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
