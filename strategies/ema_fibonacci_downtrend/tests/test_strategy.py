import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_fibonacci_downtrend as package
from strategies.ema_fibonacci_downtrend import EmaFibonacciDowntrend
from strategies.ema_fibonacci_downtrend import EmaFibonacciDowntrendConfig
from strategies.ema_fibonacci_downtrend.strategy import calculate_fibonacci_levels
from strategies.ema_fibonacci_downtrend.strategy import evaluate_signal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EmaFibonacciDowntrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.fast_ema_period, 9)
        self.assertEqual(config.medium_ema_period, 21)
        self.assertEqual(config.trend_ema_period, 55)
        self.assertEqual(config.exit_ema_period, 200)
        self.assertEqual(config.fib_length, 100)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.warmup_days, 14)

    def test_fibonacci_levels_match_source_formula(self):
        self.assertEqual(
            calculate_fibonacci_levels([110.0, 120.0], [80.0, 90.0]),
            (120.0, 110.56),
        )

    def test_short_entry_uses_actual_source_condition(self):
        self.assertEqual(
            evaluate_signal(
                previous_close=99.0,
                current_close=98.0,
                ema21=95.0,
                ema55=100.0,
                previous_ema200=105.0,
                ema200=104.0,
                high_f=101.0,
                l236=97.0,
                short_is_profitable=False,
            ),
            (True, False),
        )

    def test_exit_rules_preserve_profit_gate_and_fibonacci_guard(self):
        common = {
            "ema21": 101.0,
            "ema55": 100.0,
            "high_f": 110.0,
            "l236": 105.0,
        }
        self.assertEqual(
            evaluate_signal(
                previous_close=99.0,
                current_close=106.0,
                previous_ema200=100.0,
                ema200=105.0,
                short_is_profitable=True,
                **common,
            ),
            (False, True),
        )
        self.assertEqual(
            evaluate_signal(
                previous_close=99.0,
                current_close=106.0,
                previous_ema200=100.0,
                ema200=105.0,
                short_is_profitable=False,
                **common,
            ),
            (False, False),
        )
        self.assertEqual(
            evaluate_signal(
                previous_close=106.0,
                current_close=104.0,
                previous_ema200=110.0,
                ema200=109.0,
                short_is_profitable=False,
                **common,
            ),
            (False, True),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = EmaFibonacciDowntrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_ema_period=strategy_data["fast_ema_period"],
            medium_ema_period=strategy_data["medium_ema_period"],
            trend_ema_period=strategy_data["trend_ema_period"],
            exit_ema_period=strategy_data["exit_ema_period"],
            fib_length=strategy_data["fib_length"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )

        self.assertIsInstance(EmaFibonacciDowntrend(config), EmaFibonacciDowntrend)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertGreater(config.warmup_days * 24, config.exit_ema_period)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_and_discovery(self):
        self.assertEqual(
            package.__all__,
            ["EmaFibonacciDowntrend", "EmaFibonacciDowntrendConfig"],
        )
        self.assertTrue(issubclass(EmaFibonacciDowntrendConfig, StrategyConfig))
        self.assertTrue(issubclass(EmaFibonacciDowntrend, Strategy))
        resolved = resolve_strategy(
            "ema_fibonacci_downtrend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, EmaFibonacciDowntrend)
        self.assertIs(resolved.config_cls, EmaFibonacciDowntrendConfig)

    def test_marketplace_version_and_identity(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "ema-fibonacci-downtrend")
        self.assertTrue(manifest["version"])
        # Short-only source: shorting required, long_short directionality per precedent.
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        self.assertEqual(manifest["execution_profile"]["benchmark_directionality"], "long_short")
        self.assertTrue(manifest["execution_profile"]["shorting_required"])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_fibonacci_downtrend import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = EmaFibonacciDowntrend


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
        result = CLS._qty(stub, 100.0)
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
    assert event["strategy_slug"] == _manifest()["slug"]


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
    return EmaFibonacciDowntrendConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if short else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_reference=None,
        _advance=lambda bar, trade, is_short=False: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_short=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_from_actual_fill_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(109.9, 105.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_stop_is_rebuilt_from_avg_px_open_without_recorded_state():
    # No strategy-local stop state exists; a fresh instance protects the reconciled short.
    stub, calls, _ = _bar_stub(short=True, avg_px_open=50.0)
    CLS.on_bar(stub, _market_bar(55.0, 54.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_short_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_signal_exit_closes_reduce_only_and_no_entry_while_short():
    stub, calls, _ = _bar_stub(short=True, signals=(True, True))
    CLS.on_bar(stub, _market_bar(101.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub2, _market_bar(101.0, 100.0))
    assert calls2 == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
