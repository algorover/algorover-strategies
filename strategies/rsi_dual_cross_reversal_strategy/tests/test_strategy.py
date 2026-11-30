from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_dual_cross_reversal_strategy import RSIDualCrossReversalStrategy
from strategies.rsi_dual_cross_reversal_strategy import RSIDualCrossReversalStrategyConfig


class RSIDualCrossReversalStrategyTest(unittest.TestCase):
    def test_discovery_resolves_one_config_and_strategy(self) -> None:
        descriptor = resolve_strategy(
            "rsi_dual_cross_reversal_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, RSIDualCrossReversalStrategyConfig)
        self.assertIs(descriptor.strategy_cls, RSIDualCrossReversalStrategy)
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))

    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = RSIDualCrossReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RSIDualCrossReversalStrategy(config)

        self.assertEqual(config.fast_rsi_period, 5)
        self.assertEqual(config.slow_rsi_period, 11)
        self.assertEqual(config.signal_rsi_period, 6)
        self.assertEqual(config.oversold_threshold, 30.0)
        self.assertEqual(config.overbought_threshold, 70.0)
        self.assertEqual(strategy.fast_rsi.period, 5)
        self.assertEqual(strategy.slow_rsi.period, 11)
        self.assertEqual(strategy.signal_rsi.period, 6)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = RSIDualCrossReversalStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_rsi_period=strategy_values["fast_rsi_period"],
            slow_rsi_period=strategy_values["slow_rsi_period"],
            signal_rsi_period=strategy_values["signal_rsi_period"],
            oversold_threshold=strategy_values["oversold_threshold"],
            overbought_threshold=strategy_values["overbought_threshold"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id.value, preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertLess(config.oversold_threshold, config.overbought_threshold)
        self.assertGreaterEqual(config.warmup_days, config.slow_rsi_period)

    def test_long_signal_uses_current_cross_and_previous_oversold_value(self) -> None:
        side = RSIDualCrossReversalStrategy._entry_side(
            previous_fast=20.0,
            previous_slow=21.0,
            current_fast=22.0,
            current_slow=21.5,
            previous_signal=29.9,
            oversold=30.0,
            overbought=70.0,
        )

        self.assertEqual(side, OrderSide.BUY)

    def test_short_signal_uses_current_cross_and_previous_overbought_value(self) -> None:
        side = RSIDualCrossReversalStrategy._entry_side(
            previous_fast=80.0,
            previous_slow=79.0,
            current_fast=78.0,
            current_slow=78.5,
            previous_signal=70.1,
            oversold=30.0,
            overbought=70.0,
        )

        self.assertEqual(side, OrderSide.SELL)

    def test_thresholds_and_crossings_remain_strict(self) -> None:
        cases = (
            dict(previous_fast=20.0, previous_slow=21.0, current_fast=22.0, current_slow=21.5, previous_signal=30.0),
            dict(previous_fast=80.0, previous_slow=79.0, current_fast=78.0, current_slow=78.5, previous_signal=70.0),
            dict(previous_fast=20.0, previous_slow=21.0, current_fast=21.5, current_slow=21.5, previous_signal=29.0),
        )
        for values in cases:
            with self.subTest(values=values):
                self.assertIsNone(
                    RSIDualCrossReversalStrategy._entry_side(
                        **values,
                        oversold=30.0,
                        overbought=70.0,
                    ),
                )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_dual_cross_reversal_strategy import strategy as strategy_module
from strategies.rsi_dual_cross_reversal_strategy.strategy import RSIDualCrossReversalStrategy, RSIDualCrossReversalStrategyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-dual-cross-reversal-strategy"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RSIDualCrossReversalStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RSIDualCrossReversalStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RSIDualCrossReversalStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy_ = RSIDualCrossReversalStrategy


class _Rsi:
    def __init__(self, values):
        self._values = list(values)
        self.value = self._values.pop(0)
        self.initialized = True

    def update_raw(self, close):
        if self._values:
            self.value = self._values.pop(0)


def _bar_stub(*, long=False, short=False, pending=False, cross=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending}
    if cross == "up":
        fast, slow, signal = _Rsi([0.2, 0.4]), _Rsi([0.3, 0.3]), _Rsi([0.2, 0.2])
    elif cross == "down":
        fast, slow, signal = _Rsi([0.8, 0.6]), _Rsi([0.7, 0.7]), _Rsi([0.9, 0.9])
    else:
        fast, slow, signal = _Rsi([0.4, 0.4]), _Rsi([0.3, 0.3]), _Rsi([0.2, 0.2])
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}
    if cross == "down":
        cfg["overbought_threshold"] = 0.7  # reach the short branch on the 0-1 scale
    stub = SimpleNamespace(
        id="S-1", instrument=object(), config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        fast_rsi=fast, slow_rsi=slow, signal_rsi=signal,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _entry_side=Strategy_._entry_side,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_update_indicators", "_indicators_ready"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_cross_up_enters_long_through_sizing():
    stub, calls, _ = _bar_stub(cross="up")
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _bar_stub(short=True, cross="up")
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    live["positions"] = []
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, cross="down")
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, live2 = _bar_stub(long=True, cross="down")
    Strategy_.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    live2["positions"], live2["pending"] = [], True
    Strategy_.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_cross_does_not_add():
    stub, calls, _ = _bar_stub(long=True, cross="up")
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_uses_actual_average_entry_and_latches_without_reversal():
    stub, calls, _ = _bar_stub(short=True, cross="up", avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_position_stop_is_rebuilt_from_average_entry():
    # No per-entry state is stored: after a restart the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=50.0)
    Strategy_.on_bar(stub, _market_bar(51.0, 46.01, 47.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(51.0, 46.0, 47.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(pending=True, cross="up")
    stub._exit_pending = True
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.002},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
