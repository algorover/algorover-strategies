from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.macd_rsi_dynamic_crossover_quantitative_trading_system as strategy_package
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import (
    MacdRsiDynamicCrossoverStrategyConfig,
)
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import SourceEma
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import SourceMacd
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import (
    source_signals,
)


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


STRATEGY_NAME = "macd_rsi_dynamic_crossover_quantitative_trading_system"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalTest(unittest.TestCase):
    def test_buy_requires_bullish_cross_and_rsi_below_overbought(self) -> None:
        buy, sell = source_signals(
            macd_line=1.0,
            signal_line=0.5,
            previous_macd_line=-0.5,
            previous_signal_line=0.0,
            rsi=69.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

        buy_at_threshold, _ = source_signals(
            macd_line=1.0,
            signal_line=0.5,
            previous_macd_line=-0.5,
            previous_signal_line=0.0,
            rsi=70.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertFalse(buy_at_threshold)

    def test_sell_requires_bearish_cross_and_rsi_above_oversold(self) -> None:
        buy, sell = source_signals(
            macd_line=-1.0,
            signal_line=-0.5,
            previous_macd_line=0.5,
            previous_signal_line=0.0,
            rsi=31.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

        _, sell_at_threshold = source_signals(
            macd_line=-1.0,
            signal_line=-0.5,
            previous_macd_line=0.5,
            previous_signal_line=0.0,
            rsi=30.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertFalse(sell_at_threshold)

    def test_source_ema_and_macd_are_seeded_from_first_close(self) -> None:
        ema = SourceEma(3)
        self.assertEqual(ema.update(4.0), 4.0)
        self.assertEqual(ema.update(8.0), 6.0)

        macd = SourceMacd(2, 3, 2)
        self.assertEqual(macd.update(10.0), (0.0, 0.0))
        macd_line, signal_line = macd.update(13.0)
        self.assertAlmostEqual(macd_line, 0.5)
        self.assertAlmostEqual(signal_line, 1.0 / 3.0)


class ConfigurationTest(unittest.TestCase):
    def test_fmz_defaults_are_constructible_explicitly(self) -> None:
        config = MacdRsiDynamicCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            warmup_days=35,
            trade_start_ns=1,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_smoothing, 9)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["fast_length"], strategy["slow_length"])
        self.assertLess(strategy["rsi_oversold"], strategy["rsi_overbought"])
        self.assertGreaterEqual(strategy["warmup_days"], strategy["slow_length"])


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        config_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, StrategyConfig)
        ]
        strategy_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, Strategy)
        ]
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)
        self.assertEqual(
            set(strategy_package.__all__),
            {
                "MacdRsiDynamicCrossoverStrategy",
                "MacdRsiDynamicCrossoverStrategyConfig",
            },
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(STRATEGY_NAME)
        self.assertIs(resolved.strategy_cls, strategy_package.MacdRsiDynamicCrossoverStrategy)
        self.assertIs(
            resolved.config_cls,
            strategy_package.MacdRsiDynamicCrossoverStrategyConfig,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system import strategy as _module
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import MacdRsiDynamicCrossoverStrategy as _Strategy
from strategies.macd_rsi_dynamic_crossover_quantitative_trading_system.strategy import MacdRsiDynamicCrossoverStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "macd-rsi-dynamic-crossover-quantitative-trading-system"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.01},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01860175)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- long-only exits and latch ------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _long_stub(*, long=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False,
    )
    stub._enter = lambda *a: calls.append(("enter", _Side.BUY))
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, signal, bar=None):
    stub._advance = lambda b, trade: (signal == "buy", signal == "sell")
    stub.on_bar(bar or _vbar())


def test_flat_buy_signal_enters():
    stub, calls, _ = _long_stub()
    _run(stub, "buy")
    assert calls == [("enter", _Side.BUY)]


def test_long_does_not_add():
    stub, calls, _ = _long_stub(long=True)
    _run(stub, "buy")
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _long_stub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=90.01))
    assert calls == []
    _run(stub, "buy", _vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, "buy")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "buy")
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _long_stub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _long_stub(long=True, avg=200.0)
    _run(stub, None, _vbar(low=180.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, None, _vbar(low=180.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _long_stub(pending=True)
    _run(stub, "buy")
    assert calls == []

def test_exit_signal_closes_reduce_only_without_latch():
    stub, calls, _ = _long_stub(long=True)
    _run(stub, "sell")
    assert calls == [("close", True)] and not stub._exit_pending
