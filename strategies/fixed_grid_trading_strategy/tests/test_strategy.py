from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fixed_grid_trading_strategy import __all__
from strategies.fixed_grid_trading_strategy.strategy import FixedGridSignal
from strategies.fixed_grid_trading_strategy.strategy import FixedGridTradingStrategyConfig
from strategies.fixed_grid_trading_strategy.strategy import calculate_grid_levels


class FixedGridSignalTest(unittest.TestCase):
    def test_source_defaults_are_constructible(self) -> None:
        config = FixedGridTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            starting_price=40500.0,
            grid_percent=1.0,
        )
        self.assertEqual(float(config.starting_price), 40500.0)
        self.assertEqual(float(config.grid_percent), 1.0)

    def test_source_grid_formulas_produce_ten_levels(self) -> None:
        levels = calculate_grid_levels(40500.0, 1.0)
        self.assertEqual(len(levels.buy), 10)
        self.assertEqual(len(levels.sell), 10)
        self.assertEqual(levels.buy[0], 40095.0)
        self.assertEqual(levels.buy[-1], 36450.0)
        self.assertEqual(levels.sell[0], 40500.0)
        self.assertEqual(levels.sell[-1], 36855.0)

    def test_flat_position_enters_below_a_buy_level(self) -> None:
        signal = FixedGridSignal()
        self.assertEqual(signal.action(40094.0, is_long=False), "ENTER")
        self.assertIsNone(signal.action(40500.0, is_long=False))

    def test_long_position_exits_above_any_sell_level(self) -> None:
        signal = FixedGridSignal()
        self.assertEqual(signal.action(36856.0, is_long=True), "EXIT")
        self.assertIsNone(signal.action(36855.0, is_long=True))

    def test_source_uses_strict_threshold_comparisons(self) -> None:
        signal = FixedGridSignal()
        self.assertIsNone(signal.action(40095.0, is_long=False))
        self.assertIsNone(signal.action(36855.0, is_long=True))

    def test_invalid_numeric_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "starting_price"):
            calculate_grid_levels(0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "grid_percent"):
            calculate_grid_levels(40500.0, 0.0)
        with self.assertRaisesRegex(ValueError, "close"):
            FixedGridSignal().action(0.0, is_long=False)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.fixed_grid_trading_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, StrategyConfig)
        ]
        strategies = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, Strategy)
        ]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        FixedGridTradingStrategyConfig(**defaults["strategy"])
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertFalse(defaults["backtest"]["download"])
        self.assertTrue(marketplace["version"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "fixed_grid_trading_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "FixedGridTradingStrategy")
        self.assertEqual(resolved.config_cls.__name__, "FixedGridTradingStrategyConfig")



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.fixed_grid_trading_strategy import strategy as strategy_module
from strategies.fixed_grid_trading_strategy.strategy import FixedGridTradingStrategy

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = FixedGridTradingStrategy._qty(stub, 10.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=10.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (10.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "fixed-grid-trading-strategy"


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, trade_start_ns=1,
                               stop_loss_pct=cfg["stop_loss_pct"]),
        signal=FixedGridSignal(starting_price=200.0, grid_percent=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(FixedGridTradingStrategy, name), stub))
    return stub, calls, state


def _market_bar(low, close, ts=10):
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_below_buy_level_enters_through_sizing():
    stub, calls, _ = _bar_stub()
    FixedGridTradingStrategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_stop_loss_uses_actual_average_entry_and_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(90.01, 95.0))
    assert calls == []
    FixedGridTradingStrategy.on_bar(stub, _market_bar(90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(80.0, 85.0))
    state.update(long=False, positions=[], pending=True)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(80.0, 85.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    state["pending"] = False
    FixedGridTradingStrategy.on_bar(stub, _market_bar(80.0, 85.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 85.0)


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    FixedGridTradingStrategy.on_bar(stub, _market_bar(150.0, 150.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_rebuilds_stop_from_average_entry():
    # After a restart only the cached average entry is known; the stop is derived from it.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=120.0)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(108.01, 110.0))
    assert calls == []
    FixedGridTradingStrategy.on_bar(stub, _market_bar(108.0, 110.0))
    assert ("close", INSTRUMENT, True) in calls


def test_source_sell_condition_closes_reduce_only_and_long_never_adds():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=190.0)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(190.0, 199.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=190.0)
    FixedGridTradingStrategy.on_bar(stub2, _market_bar(181.0, 181.0))
    assert calls2 == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _bar_stub(pending=True)
    FixedGridTradingStrategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FixedGridTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.05},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"warmup_days": -1},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FixedGridTradingStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FixedGridTradingStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1.0 HYPE at the 61.146 median close on 1000 capital at 1x.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction \
        == pytest.approx(1.0 * 61.146)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
