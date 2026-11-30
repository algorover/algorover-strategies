from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_dual_directional_trading_strategy_with_initial_stop_loss.strategy import (
    RsiDualDirectionalTradingStrategyWithInitialStopLossConfig,
)
from strategies.rsi_dual_directional_trading_strategy_with_initial_stop_loss.strategy import classify_rsi_cross
from strategies.rsi_dual_directional_trading_strategy_with_initial_stop_loss.strategy import stop_prices


class SignalContractTest(unittest.TestCase):
    def test_entry_crosses_preserve_fmz_direction(self) -> None:
        self.assertEqual(classify_rsi_cross(59.9, 60.0), "ENTER_LONG")
        self.assertEqual(classify_rsi_cross(40.1, 40.0), "ENTER_SHORT")
        self.assertEqual(classify_rsi_cross(30.0, 70.0), "ENTER_LONG")
        self.assertEqual(classify_rsi_cross(70.0, 30.0), "ENTER_SHORT")

    def test_exit_crosses_preserve_strict_previous_value(self) -> None:
        self.assertEqual(classify_rsi_cross(60.1, 60.0), "EXIT_LONG")
        self.assertEqual(classify_rsi_cross(39.9, 40.0), "EXIT_SHORT")
        self.assertIsNone(classify_rsi_cross(60.0, 61.0))
        self.assertIsNone(classify_rsi_cross(40.0, 39.0))

    def test_stop_prices_are_recalculated_from_each_close(self) -> None:
        self.assertEqual(stop_prices(100.0, 6.0), (94.0, 106.0))
        self.assertEqual(stop_prices(120.0, 6.0), (112.8, 127.2))


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = RsiDualDirectionalTradingStrategyWithInitialStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            initial_stop_loss_percentage=6.0,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.initial_stop_loss_percentage, 6.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = RsiDualDirectionalTradingStrategyWithInitialStopLossConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.rsi_length + 2)
        self.assertGreater(config.initial_stop_loss_percentage, 0.0)
        self.assertLess(config.initial_stop_loss_percentage, 100.0)

    def test_local_discovery_resolves_public_classes(self) -> None:
        descriptor = resolve_strategy(
            "rsi_dual_directional_trading_strategy_with_initial_stop_loss",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, RsiDualDirectionalTradingStrategyWithInitialStopLossConfig)
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "RsiDualDirectionalTradingStrategyWithInitialStopLoss",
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

from strategies.rsi_dual_directional_trading_strategy_with_initial_stop_loss import strategy as strategy_module
from strategies.rsi_dual_directional_trading_strategy_with_initial_stop_loss.strategy import RsiDualDirectionalTradingStrategyWithInitialStopLoss, RsiDualDirectionalTradingStrategyWithInitialStopLossConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-dual-directional-trading-strategy-with-initial-stop-loss"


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
        result = RsiDualDirectionalTradingStrategyWithInitialStopLoss._qty(stub, 100.0)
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
    return RsiDualDirectionalTradingStrategyWithInitialStopLossConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiDualDirectionalTradingStrategyWithInitialStopLoss(_config())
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
Strategy_ = RsiDualDirectionalTradingStrategyWithInitialStopLoss


def _bar_stub(*, long=False, short=False, pending=False, action=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=6.0,
                               initial_stop_loss_percentage=6.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        signal=SimpleNamespace(update=lambda close: action),
        long_stop=None, short_stop=None, _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_loss_stop_hit", "_latch_exit", "_is_flat", "_open_or_reverse"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_cross_enters_through_sizing_and_sets_close_stops():
    stub, calls, _ = _bar_stub(action="ENTER_LONG")
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert (stub.long_stop, stub.short_stop) == (94.0, 106.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _bar_stub(short=True, action="ENTER_LONG")
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    live["positions"] = []
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, action="ENTER_SHORT")
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, live2 = _bar_stub(long=True, action="ENTER_SHORT")
    Strategy_._process_bar(stub2, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    live2["positions"], live2["pending"] = [], True
    Strategy_.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_cross_does_not_add():
    stub, calls, _ = _bar_stub(long=True, action="ENTER_LONG")
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == []


def test_exit_cross_is_reduce_only():
    stub, calls, _ = _bar_stub(short=True, action="EXIT_SHORT")
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]


def test_source_close_anchored_stop_latches_exit():
    stub, calls, _ = _bar_stub(long=True, action="ENTER_SHORT", avg_px_open=100.0)
    stub.long_stop = 99.5
    Strategy_._process_bar(stub, _market_bar(101.0, 99.5, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_average_entry_stop_and_restart_rebuild():
    # No per-entry state: after a restart the loss stop derives from avg_px_open.
    stub, calls, live = _bar_stub(short=True, avg_px_open=100.0)
    Strategy_._process_bar(stub, _market_bar(105.99, 99.0, 104.0), allow_orders=True)
    assert calls == []
    stub.short_stop = None
    Strategy_._process_bar(stub, _market_bar(106.0, 99.0, 104.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(pending=True, action="ENTER_LONG")
    stub._exit_pending = True
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    Strategy_._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"initial_stop_loss_percentage": 0.05},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
