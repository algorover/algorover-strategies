from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.swing_trading_momentum_ma_crossover.strategy import SwingTradingMomentumMaCrossoverConfig
from strategies.swing_trading_momentum_ma_crossover.strategy import SwingTradingMomentumMaCrossoverStrategy
from strategies.swing_trading_momentum_ma_crossover.strategy import crossover_signal


class SourceSignalTest(unittest.TestCase):
    def test_long_requires_crossover_and_strict_rsi_threshold(self) -> None:
        values = {
            "previous_short_ma": 99.0,
            "previous_long_ma": 100.0,
            "short_ma": 101.0,
            "long_ma": 100.0,
            "rsi": 50.1,
        }
        self.assertEqual(crossover_signal(**values), 1)
        self.assertEqual(crossover_signal(**(values | {"rsi": 50.0})), 0)
        self.assertEqual(
            crossover_signal(**(values | {"previous_short_ma": 101.0})),
            0,
        )

    def test_short_requires_crossunder_and_strict_rsi_threshold(self) -> None:
        values = {
            "previous_short_ma": 101.0,
            "previous_long_ma": 100.0,
            "short_ma": 99.0,
            "long_ma": 100.0,
            "rsi": 49.9,
        }
        self.assertEqual(crossover_signal(**values), -1)
        self.assertEqual(crossover_signal(**(values | {"rsi": 50.0})), 0)
        self.assertEqual(
            crossover_signal(**(values | {"previous_short_ma": 99.0})),
            0,
        )


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = SwingTradingMomentumMaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(
            (
                config.short_ma_period,
                config.long_ma_period,
                config.rsi_period,
                config.macd_fast_period,
                config.macd_slow_period,
                config.macd_signal_period,
                config.bb_period,
                config.bb_multiplier,
            ),
            (20, 50, 14, 12, 26, 9, 20, 2.0),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = SwingTradingMomentumMaCrossoverConfig(
            **(
                strategy
                | {
                    "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                    "bar_type": BarType.from_str(strategy["bar_type"]),
                }
            ),
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_ma_period, config.long_ma_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)

    def test_local_discovery_resolves_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "swing_trading_momentum_ma_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, SwingTradingMomentumMaCrossoverConfig)
        self.assertIs(descriptor.strategy_cls, SwingTradingMomentumMaCrossoverStrategy)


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

from strategies.swing_trading_momentum_ma_crossover import strategy as strategy_module
from strategies.swing_trading_momentum_ma_crossover.strategy import SwingTradingMomentumMaCrossoverStrategy as _Strategy
from strategies.swing_trading_momentum_ma_crossover.strategy import SwingTradingMomentumMaCrossoverConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == "swing-trading-momentum-ma-crossover"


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
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.1}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.63925)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ['stop_loss_pct']:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close), ts_event=10)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 101.0))
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False))
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 100.0 - 5.0 + 0.01, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 100.0 - 5.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.0 + 2 * 5.0 - 0.01, 199.0, 200.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(200.0 + 2 * 5.0, 199.0, 200.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_bars_before_trade_start_never_open():
    stub, calls, _ = _bar_stub(signals=(True, False))
    stub.config.trade_start_ns = 11
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
