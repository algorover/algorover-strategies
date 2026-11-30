from __future__ import annotations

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

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_rsi_trading_strategy.strategy import DynamicRsiTradingConfig
from strategies.dynamic_rsi_trading_strategy.strategy import entry_signals
from strategies.dynamic_rsi_trading_strategy.strategy import exit_signals
from strategies.dynamic_rsi_trading_strategy.strategy import DynamicRsiTradingStrategy
from strategies.dynamic_rsi_trading_strategy import strategy as strategy_module


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_DIR
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DynamicRsiTradingStrategy
CONFIG_CLS = DynamicRsiTradingConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-rsi-trading-strategy"
# Legacy fixed trade_size 1.0 BTC at the benchmark-window median close 63924.6 / 100000.
LEGACY_NOTIONAL = 1.0 * 63924.6 / 100000.0
STOP_PARAMS = ("stop_loss_pct",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class SourceSemanticsTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicRsiTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.trailing_stop_percentage, 3.0)
        self.assertEqual(config.profit_target_percentage, 20.0)
        self.assertEqual(config.oversold_level, 30.0)
        self.assertEqual(config.overbought_level, 70.0)

    def test_entry_directions_match_pine_source(self) -> None:
        self.assertEqual(
            entry_signals(
                previous_rsi=30.0,
                rsi=31.0,
                oversold_level=30.0,
                overbought_level=70.0,
            ),
            (True, False),
        )
        self.assertEqual(
            entry_signals(
                previous_rsi=71.0,
                rsi=69.0,
                oversold_level=30.0,
                overbought_level=70.0,
            ),
            (False, True),
        )

    def test_profit_expression_uses_absolute_bar_change(self) -> None:
        long_exit = exit_signals(
            is_long=True,
            previous_rsi=50.0,
            rsi=51.0,
            previous_close=100.0,
            close=100.21,
            previous_trailing_stop=97.0,
            trailing_stop=97.2037,
            oversold_level=30.0,
            overbought_level=70.0,
            profit_target_percentage=20.0,
        )
        short_exit = exit_signals(
            is_long=False,
            previous_rsi=50.0,
            rsi=49.0,
            previous_close=100.0,
            close=99.79,
            previous_trailing_stop=103.0,
            trailing_stop=102.7837,
            oversold_level=30.0,
            overbought_level=70.0,
            profit_target_percentage=20.0,
        )
        self.assertEqual(long_exit, (False, False, True))
        self.assertEqual(short_exit, (False, False, True))

    def test_dynamic_trailing_series_matches_source_cross_logic(self) -> None:
        same_side_exit = exit_signals(
            is_long=True,
            previous_rsi=50.0,
            rsi=51.0,
            previous_close=100.0,
            close=99.0,
            previous_trailing_stop=97.0,
            trailing_stop=96.03,
            oversold_level=30.0,
            overbought_level=70.0,
            profit_target_percentage=200.0,
        )
        reversal_exit = exit_signals(
            is_long=True,
            previous_rsi=50.0,
            rsi=51.0,
            previous_close=100.0,
            close=99.0,
            previous_trailing_stop=103.0,
            trailing_stop=96.03,
            oversold_level=30.0,
            overbought_level=70.0,
            profit_target_percentage=200.0,
        )
        self.assertEqual(same_side_exit, (False, False, False))
        self.assertEqual(reversal_exit, (False, True, False))


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DynamicRsiTradingConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.rsi_period * 4)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "dynamic_rsi_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = __import__(
            "strategies.dynamic_rsi_trading_strategy",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            ["DynamicRsiTradingConfig", "DynamicRsiTradingStrategy"],
        )

    def test_python_sources_are_english_only(self) -> None:
        for source_path in PACKAGE_DIR.rglob("*.py"):
            source = source_path.read_text()
            self.assertNotRegex(source, r"[\u3400-\u9fff]", source_path.name)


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




def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _act(stub, **kw):
    base = dict(enter_long=False, enter_short=False, is_long=False, is_short=False,
                signal_exit=False, price=100.0)
    Strategy._act(stub, **{**base, **kw})


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    _act(stub, enter_long=True, is_short=True, signal_exit=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_entry_does_not_add_and_flat_entry_opens():
    stub, calls, _ = _stub(long=True)
    _act(stub, enter_long=True, is_long=True)
    assert calls == []
    stub, calls, _ = _stub()
    _act(stub, enter_short=True)
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _stub(pending=True)
    _act(stub, enter_short=True)
    assert calls == []


def test_signal_exit_is_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True)
    _act(stub, is_long=True, signal_exit=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_loss_boundaries_use_actual_average_entry():
    stub, _, _ = _stub(long=True)
    assert not Strategy._stop_hit(stub, 101.0, 95.01, is_long=True)
    assert Strategy._stop_hit(stub, 101.0, 95.0, is_long=True)
    assert not Strategy._stop_hit(stub, 104.99, 99.0, is_long=False)
    assert Strategy._stop_hit(stub, 105.0, 99.0, is_long=False)
    stub, _, _ = _stub(long=True, open_positions=[])
    assert Strategy._stop_hit(stub, 101.0, 99.0, is_long=True)


def _bar(high, low, close, ts=10):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _process_stub(*, long=False, pending=False):
    stub, calls, state = _stub(long=long, pending=pending)
    stub.config = SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                                  trailing_stop_percentage=3.0, profit_target_percentage=20.0,
                                  oversold_level=30.0, overbought_level=70.0)
    stub.rsi = SimpleNamespace(update_raw=lambda close: None, initialized=True, value=0.31)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False)
    stub._previous_rsi = 29.0
    stub._previous_close = 100.0
    stub._trailing_stop = None
    stub._act = MethodType(Strategy._act, stub)
    return stub, calls, state


def test_stop_loss_latches_and_blocks_entries_on_the_bar():
    stub, calls, _ = _process_stub(long=True)
    Strategy._process_bar(stub, _bar(101.0, 95.0, 95.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _process_stub(pending=True)
    stub._exit_pending = True
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._previous_rsi = 29.0
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
