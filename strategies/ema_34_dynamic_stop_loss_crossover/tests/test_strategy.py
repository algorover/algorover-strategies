from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from strategies.ema_34_dynamic_stop_loss_crossover import Ema34DynamicStopLossCrossover
from strategies.ema_34_dynamic_stop_loss_crossover import Ema34DynamicStopLossCrossoverConfig
from strategies.ema_34_dynamic_stop_loss_crossover.strategy import crossed_above_ema
from strategies.ema_34_dynamic_stop_loss_crossover.strategy import exit_reason
from strategies.ema_34_dynamic_stop_loss_crossover.strategy import make_trade_levels
from strategies.ema_34_dynamic_stop_loss_crossover.strategy import updated_stop_loss


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalTests(unittest.TestCase):
    def test_cross_requires_current_above_and_previous_not_above(self) -> None:
        self.assertTrue(
            crossed_above_ema(
                previous_close=99.0,
                previous_ema=100.0,
                close=101.0,
                ema=100.5,
            ),
        )
        self.assertFalse(
            crossed_above_ema(
                previous_close=101.0,
                previous_ema=100.0,
                close=102.0,
                ema=100.5,
            ),
        )
        self.assertFalse(
            crossed_above_ema(
                previous_close=99.0,
                previous_ema=100.0,
                close=100.5,
                ema=100.5,
            ),
        )

    def test_levels_use_signal_close_and_previous_bar_low(self) -> None:
        levels = make_trade_levels(entry_price=105.0, previous_low=100.0, take_profit_rr=10.0)
        self.assertEqual(levels.entry_price, 105.0)
        self.assertEqual(levels.initial_stop, 100.0)
        self.assertEqual(levels.risk, 5.0)
        self.assertEqual(levels.take_profit, 155.0)

    def test_break_even_uses_close_at_exact_three_r(self) -> None:
        self.assertEqual(
            updated_stop_loss(
                close=120.0,
                entry_price=105.0,
                risk=5.0,
                current_stop=100.0,
                break_even_rr=3.0,
            ),
            105.0,
        )
        self.assertEqual(
            updated_stop_loss(
                close=119.99,
                entry_price=105.0,
                risk=5.0,
                current_stop=100.0,
                break_even_rr=3.0,
            ),
            100.0,
        )

    def test_stop_has_priority_when_both_levels_are_touched(self) -> None:
        self.assertEqual(
            exit_reason(low=99.0, high=156.0, stop_loss=100.0, take_profit=155.0),
            "STOP_LOSS",
        )
        self.assertEqual(
            exit_reason(low=101.0, high=155.0, stop_loss=100.0, take_profit=155.0),
            "TAKE_PROFIT",
        )
        self.assertIsNone(
            exit_reason(low=101.0, high=154.0, stop_loss=100.0, take_profit=155.0),
        )


class PackageTests(unittest.TestCase):
    def test_package_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "ema_34_dynamic_stop_loss_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, Ema34DynamicStopLossCrossover)
        self.assertIs(descriptor.config_cls, Ema34DynamicStopLossCrossoverConfig)
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))

    def test_recommended_preset_and_marketplace_contract(self) -> None:
        default_config = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(
            default_config["strategy"]["instrument_id"],
            default_config["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            default_config["strategy"]["bar_type"],
            default_config["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(default_config["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])


# --- V3 header -----------------------------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.ema_34_dynamic_stop_loss_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BNBUSDT-PERP.BINANCE"
Strategy = strategy_module.Ema34DynamicStopLossCrossover
CONFIG_CLS = strategy_module.Ema34DynamicStopLossCrossoverConfig
SIZE_METHOD = "_qty"
SLUG = "ema-34-dynamic-stop-loss-crossover"
LEGACY_NOTIONAL = 1.0
STOP_PARAM = "break_even_rr"
INVALID = [{'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'break_even_rr': 0.05}, {'break_even_rr': 10.0}]




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

BAR = BarType.from_str("BNBUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _hbar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


class _Ema:
    def __init__(self, values):
        self._values = list(values)
        self.value = None
        self.initialized = True

    def update_raw(self, close):
        self.value = self._values.pop(0)


def _e34_stub(*, long=False, pending=False, ema_values=(100.0,), in_trade=False, qty=1.0):
    calls = []
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, break_even_rr=3.0,
                               take_profit_rr=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        ema=_Ema(ema_values), log=SimpleNamespace(info=lambda msg: None),
        _previous_close=99.0, _previous_low=95.0, _previous_ema=100.0,
        _in_trade=in_trade, _entry_price=None, _risk=None, _stop_loss=None, _take_profit=None,
        _exit_pending=False,
        _has_pending_orders=lambda: pending,
        _qty=lambda price: qty,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.side)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side)),
    )
    for name in ("_latch_exit", "_enter_long", "_clear_trade_state"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_cross_entry_goes_through_sizing_and_freezes_levels():
    stub, calls = _e34_stub(ema_values=(100.5,))
    Strategy.on_bar(stub, _hbar(102.0, 99.0, 101.0))
    assert calls == [("submit", OrderSide.BUY)]
    assert (stub._in_trade, stub._stop_loss, stub._take_profit) == (True, 95.0, 161.0)


def test_rejected_sizing_leaves_no_trade_state():
    stub, calls = _e34_stub(ema_values=(100.5,), qty=None)
    Strategy.on_bar(stub, _hbar(102.0, 99.0, 101.0))
    assert calls == [] and stub._in_trade is False


def test_stop_hit_cancels_closes_reduce_only_and_latches():
    stub, calls = _e34_stub(long=True, in_trade=True, ema_values=(100.0,))
    stub._entry_price, stub._risk, stub._stop_loss, stub._take_profit = 105.0, 5.0, 100.0, 155.0
    Strategy.on_bar(stub, _hbar(104.0, 100.0, 103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_trade is False


def test_long_without_trade_state_is_closed_and_blocks_entry():
    stub, calls = _e34_stub(long=True, ema_values=(100.5,))
    Strategy.on_bar(stub, _hbar(102.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _e34_stub(pending=True, ema_values=(100.5, 100.6))
    stub._exit_pending = True
    Strategy.on_bar(stub, _hbar(102.0, 99.0, 101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending_orders = lambda: False
    stub._previous_close, stub._previous_ema = 99.0, 100.0
    Strategy.on_bar(stub, _hbar(102.0, 99.5, 101.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


if __name__ == "__main__":
    unittest.main()
