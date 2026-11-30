from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_moving_average_bullish_quantitative_trading_strategy as strategy_package
from strategies.macd_moving_average_bullish_quantitative_trading_strategy.strategy import (
    MacdMovingAverageBullishStrategyConfig,
)
from strategies.macd_moving_average_bullish_quantitative_trading_strategy.strategy import (
    long_entry_signal,
)
from strategies.macd_moving_average_bullish_quantitative_trading_strategy.strategy import (
    long_exit_signal,
)


class SignalRulesTest(unittest.TestCase):
    def test_long_entry_requires_all_source_conditions(self) -> None:
        self.assertTrue(
            long_entry_signal(
                previous_macd=0.05,
                previous_signal=0.10,
                macd=0.20,
                signal=0.15,
                close=101.0,
                sma=100.0,
            )
        )
        self.assertFalse(
            long_entry_signal(
                previous_macd=-0.20,
                previous_signal=-0.10,
                macd=-0.05,
                signal=-0.10,
                close=101.0,
                sma=100.0,
            )
        )
        self.assertFalse(
            long_entry_signal(
                previous_macd=0.05,
                previous_signal=0.10,
                macd=0.20,
                signal=0.15,
                close=99.0,
                sma=100.0,
            )
        )

    def test_equal_previous_values_can_start_a_crossover(self) -> None:
        self.assertTrue(
            long_entry_signal(
                previous_macd=0.10,
                previous_signal=0.10,
                macd=0.20,
                signal=0.15,
                close=101.0,
                sma=100.0,
            )
        )

    def test_exit_uses_strict_close_below_sma(self) -> None:
        self.assertTrue(long_exit_signal(close=99.0, sma=100.0))
        self.assertFalse(long_exit_signal(close=100.0, sma=100.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMovingAverageBullishStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            macd_short_length=12,
            macd_long_length=26,
            macd_signal_length=9,
            sma_length=20,
            warmup_days=35,
        )
        self.assertEqual(config.macd_short_length, 12)
        self.assertEqual(config.macd_long_length, 26)
        self.assertEqual(config.macd_signal_length, 9)
        self.assertEqual(config.sma_length, 20)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMovingAverageBullishStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_short_length, config.macd_long_length)
        required_bars = config.macd_long_length + config.macd_signal_length - 1
        self.assertGreaterEqual(config.warmup_days, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_moving_average_bullish_quantitative_trading_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdMovingAverageBullishStrategy")
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MacdMovingAverageBullishStrategyConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdMovingAverageBullishStrategy", "MacdMovingAverageBullishStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "macd-moving-average-bullish-quantitative-trading-strategy",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.macd_moving_average_bullish_quantitative_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdMovingAverageBullishStrategy
CONFIG_CLS = strategy_module.MacdMovingAverageBullishStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-moving-average-bullish-quantitative-trading-strategy"
LEGACY_NOTIONAL = 0.0122266
INVALID = [{"order_fraction": 0.02}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]
SIGNAL_ATTR, ENTER_ATTR = "_process_bar", "_enter_long"
ENTRY, EXIT = (True, False), (False, True)
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_is_long", "_has_pending_orders"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Long-only loss-exit behaviour (stubbed engine) --------------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signals=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    setattr(stub, SIGNAL_ATTR, lambda *a, **k: signals)
    setattr(stub, ENTER_ATTR, lambda price: calls.append(("enter", price)))
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_entry_signal_enters():
    stub, calls, _ = _bar_stub(signals=ENTRY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_long_signal_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=EXIT)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", True)]


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=ENTRY, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 92.01, 95.0))
    assert ("cancel",) not in calls
    stub, calls, _ = _bar_stub(long=True, signals=ENTRY, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 92.0, 95.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert not _entries(calls)


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signals=ENTRY, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signals=ENTRY)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls) == [("enter", 100.0)]


def test_open_position_or_pending_order_blocks_another_entry():
    stub, calls, _ = _bar_stub(long=True, signals=ENTRY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(pending=True, signals=ENTRY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
