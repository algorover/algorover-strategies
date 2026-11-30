from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_moving_average_bollinger_macd.strategy import DualMovingAverageBollingerMacdConfig
from strategies.dual_moving_average_bollinger_macd.strategy import _FloatingPointExit
from strategies.dual_moving_average_bollinger_macd.strategy import _MacdBollingerSignal


class MacdBollingerSignalTest(unittest.TestCase):
    def test_constant_prices_remain_neutral(self) -> None:
        signal = _MacdBollingerSignal(2, 4, 2, 3, 1.0)

        directions = [signal.update(100.0) for _ in range(8)]

        self.assertEqual(directions, [0] * 8)

    def test_crossovers_keep_fmz_direction(self) -> None:
        upward = _MacdBollingerSignal(2, 4, 2, 3, 1.0)
        downward = _MacdBollingerSignal(2, 4, 2, 3, 1.0)

        long_directions = [upward.update(value) for value in [100.0, 100.0, 100.0, 120.0]]
        short_directions = [downward.update(value) for value in [100.0, 100.0, 100.0, 80.0]]

        self.assertEqual(long_directions[-1], 1)
        self.assertEqual(short_directions[-1], -1)

    def test_reset_clears_indicator_state(self) -> None:
        signal = _MacdBollingerSignal(2, 4, 2, 3, 1.0)
        signal.update(100.0)
        signal.update(120.0)

        signal.reset()

        self.assertEqual(list(signal.closes), [])
        self.assertIsNone(signal.fast_ema)
        self.assertIsNone(signal.previous_macd)


class FloatingPointExitTest(unittest.TestCase):
    def test_long_target_and_stop_use_absolute_points(self) -> None:
        exit_state = _FloatingPointExit(60.0, 30.0)
        exit_state.refresh(1000.0, True)

        self.assertFalse(exit_state.touched(1059.0, 971.0, True))
        self.assertTrue(exit_state.touched(1060.0, 990.0, True))
        self.assertTrue(exit_state.touched(1020.0, 970.0, True))

    def test_short_target_and_stop_use_absolute_points(self) -> None:
        exit_state = _FloatingPointExit(60.0, 30.0)
        exit_state.refresh(1000.0, False)

        self.assertFalse(exit_state.touched(1029.0, 941.0, False))
        self.assertTrue(exit_state.touched(1010.0, 940.0, False))
        self.assertTrue(exit_state.touched(1030.0, 980.0, False))


class StrategyPackageTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = DualMovingAverageBollingerMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_multiplier, 2.0)
        self.assertEqual(config.profit_target, 60.0)
        self.assertEqual(config.stop_loss, 30.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).with_name("configs") / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualMovingAverageBollingerMacdConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_length=strategy["fast_length"],
            slow_length=strategy["slow_length"],
            signal_length=strategy["signal_length"],
            bb_length=strategy["bb_length"],
            bb_multiplier=strategy["bb_multiplier"],
            profit_target=strategy["profit_target"],
            stop_loss=strategy["stop_loss"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreater(config.warmup_days * 24, config.slow_length)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = importlib.import_module("strategies.dual_moving_average_bollinger_macd")
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dual_moving_average_bollinger_macd import strategy as strategy_module
from strategies.dual_moving_average_bollinger_macd.strategy import DualMovingAverageBollingerMacd as CLS
from strategies.dual_moving_average_bollinger_macd.strategy import DualMovingAverageBollingerMacdConfig as CONFIG_CLS

PACKAGE = Path(__file__).resolve().parent


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._position_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    else:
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, direction=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "long": long, "short": short, "active": False}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"],
                                  is_net_short=lambda i: holder["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        signal=SimpleNamespace(update=lambda close: direction),
        exit=strategy_module._FloatingPointExit(1000.0, 1000.0),
        pending_side=None, last_close=None, _exit_pending=False,
        _has_active_orders=lambda: holder["active"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side: calls.append(("enter", side)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_apply_signal", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=value(high), low=value(low), close=value(close))


def test_long_stop_from_actual_fill_latches_reduce_only_until_flat():
    stub, calls, holder = _bar_stub(long=True, direction=1)
    CLS.on_bar(stub, _bar(101.0, 95.01, 99.0))
    assert calls == []
    CLS.on_bar(stub, _bar(101.0, 95.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], active=True)
    CLS.on_bar(stub, _bar(101.0, 90.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["active"] = False
    CLS.on_bar(stub, _bar(101.0, 90.0, 99.0))
    assert stub._exit_pending is False


def test_short_stop_uses_high_above_average_entry():
    stub, calls, _ = _bar_stub(short=True)
    CLS.on_bar(stub, _bar(104.99, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_reversal_closes_first_and_does_not_open_while_opposite_side_open():
    stub, calls, holder = _bar_stub(long=True, direction=-1)
    CLS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]
    assert stub.pending_side == OrderSide.SELL
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub.on_position_closed(event)  # position still reported open: no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub.pending_side = OrderSide.SELL
    holder.update(long=False, positions=[])
    stub.on_position_closed(event)
    assert calls[-1] == ("enter", OrderSide.SELL)


def test_reversal_not_opened_during_exit_latch():
    stub, calls, holder = _bar_stub()
    stub.pending_side = OrderSide.BUY
    stub._exit_pending = True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
