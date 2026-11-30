import ast
import json
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.long_term_moving_average_crossover_renko_strategy as strategy_package
from strategies.long_term_moving_average_crossover_renko_strategy import (
    LongTermMovingAverageCrossoverRenkoStrategy,
)
from strategies.long_term_moving_average_crossover_renko_strategy import (
    LongTermMovingAverageCrossoverRenkoStrategyConfig,
)
from strategies.long_term_moving_average_crossover_renko_strategy.strategy import _Smma
from strategies.long_term_moving_average_crossover_renko_strategy.strategy import _Tema
from strategies.long_term_moving_average_crossover_renko_strategy.strategy import _exit_signal
from strategies.long_term_moving_average_crossover_renko_strategy.strategy import _long_signal
from strategies.long_term_moving_average_crossover_renko_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Cls = LongTermMovingAverageCrossoverRenkoStrategy


class LongTermMovingAverageCrossoverRenkoStrategyTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = LongTermMovingAverageCrossoverRenkoStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            tema_length=5,
            sma_length=3,
            smma_length=30,
            min_gain_percent=2.0,
            avg_protection=True,
            gain_protection=True,
            initial_capital=100000.0,
            order_fraction=1.0,
            warmup_days=35,
        )

        strategy = LongTermMovingAverageCrossoverRenkoStrategy(config)

        self.assertEqual(strategy.config.tema_length, 5)
        self.assertEqual(strategy.config.sma_length, 3)
        self.assertEqual(strategy.config.smma_length, 30)
        self.assertEqual(strategy.config.min_gain_percent, 2.0)
        self.assertTrue(strategy.config.avg_protection)
        self.assertTrue(strategy.config.gain_protection)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])

        config = LongTermMovingAverageCrossoverRenkoStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, config.smma_length)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [LongTermMovingAverageCrossoverRenkoStrategyConfig])
        self.assertEqual(strategies, [LongTermMovingAverageCrossoverRenkoStrategy])

    def test_tema_uses_the_source_three_ema_formula(self):
        indicator = _Tema(2)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertIsNone(values[0])
        self.assertAlmostEqual(values[-1], 4.078189300411522)

    def test_smma_seeds_with_sma_then_uses_recursive_updates(self):
        indicator = _Smma(3)

        self.assertIsNone(indicator.update(3.0))
        self.assertIsNone(indicator.update(6.0))
        self.assertEqual(indicator.update(9.0), 6.0)
        self.assertEqual(indicator.update(12.0), 8.0)

    def test_long_signal_preserves_cross_direction_and_tema_filter(self):
        self.assertTrue(_long_signal(1.0, 1.0, 2.0, 1.5, 3.0))
        self.assertFalse(_long_signal(1.0, 1.0, 2.0, 1.5, 1.0))
        self.assertFalse(_long_signal(2.0, 1.0, 3.0, 2.0, 4.0))

    def test_gain_protection_applies_only_on_the_crossunder_bar(self):
        self.assertTrue(_exit_signal(2.0, 2.0, 1.0, 1.5, 102.0, 100.0, True, 2.0))
        self.assertFalse(_exit_signal(2.0, 2.0, 1.0, 1.5, 101.0, 100.0, True, 2.0))
        self.assertTrue(_exit_signal(2.0, 2.0, 1.0, 1.5, 90.0, 100.0, False, 2.0))
        self.assertFalse(_exit_signal(1.0, 2.0, 0.5, 1.0, 110.0, 100.0, True, 2.0))


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = Cls._quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "long-term-moving-average-crossover-renko-strategy"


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


def _bar_stub(*, long=False, pending=False, update=(None, None, None), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               gain_protection=True, min_gain_percent=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _previous_tema=1.0, _previous_sma=1.0,
        _update=lambda close: update,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_average_entry_price"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_loss_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Cls.on_bar(stub, _market_bar(90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _market_bar(90.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_restart_without_state_rebuilds_stop_from_average_entry():
    # A restarted strategy has no latch state; the stop comes from avg_px_open alone.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=250.0)
    Cls.on_bar(stub, _market_bar(225.0, 230.0))
    assert calls == [("cancel",), ("close", True)]


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Cls.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_without_pending():
    entry = (2.0, 1.5, 3.0)  # tema crosses above sma while below smma -> long signal
    stub, calls, _ = _bar_stub(pending=True, update=entry)
    stub._exit_pending = True
    Cls.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    Cls.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return LongTermMovingAverageCrossoverRenkoStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"min_gain_percent": -1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.95)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}
