from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.key_reversal_up_backtest import __all__
from strategies.key_reversal_up_backtest.strategy import (
    KeyReversalUpBacktestStrategy,
    KeyReversalUpBacktestStrategyConfig,
    exit_threshold_hit,
    key_reversal_up_signal,
)


class KeyReversalUpSignalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = KeyReversalUpBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            lookback_bars=1,
            take_profit_pips=20.0,
            stop_loss_pips=10.0,
        )
        self.assertEqual(config.lookback_bars, 1)
        self.assertEqual(config.take_profit_pips, 20.0)
        self.assertEqual(config.stop_loss_pips, 10.0)

    def test_signal_requires_new_low_and_higher_close(self) -> None:
        self.assertTrue(
            key_reversal_up_signal(
                lows=[100.0, 99.0],
                closes=[101.0, 102.0],
                lookback_bars=1,
            )
        )
        self.assertFalse(
            key_reversal_up_signal(
                lows=[100.0, 101.0],
                closes=[101.0, 102.0],
                lookback_bars=1,
            )
        )
        self.assertFalse(
            key_reversal_up_signal(
                lows=[100.0, 99.0],
                closes=[101.0, 100.0],
                lookback_bars=1,
            )
        )

    def test_signal_uses_only_preceding_lookback_window(self) -> None:
        self.assertTrue(
            key_reversal_up_signal(
                lows=[80.0, 100.0, 99.0, 98.0],
                closes=[90.0, 101.0, 100.0, 102.0],
                lookback_bars=2,
            )
        )

    def test_signal_requires_complete_warmup(self) -> None:
        self.assertFalse(
            key_reversal_up_signal(
                lows=[100.0, 99.0],
                closes=[101.0, 102.0],
                lookback_bars=2,
            )
        )

    def test_stop_and_take_profit_are_absolute_price_offsets(self) -> None:
        self.assertTrue(
            exit_threshold_hit(
                high=119.0,
                low=90.0,
                entry_anchor=100.0,
                take_profit_pips=20.0,
                stop_loss_pips=10.0,
            )
        )
        self.assertTrue(
            exit_threshold_hit(
                high=120.0,
                low=91.0,
                entry_anchor=100.0,
                take_profit_pips=20.0,
                stop_loss_pips=10.0,
            )
        )
        self.assertFalse(
            exit_threshold_hit(
                high=119.99,
                low=90.01,
                entry_anchor=100.0,
                take_profit_pips=20.0,
                stop_loss_pips=10.0,
            )
        )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        KeyReversalUpBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            KeyReversalUpBacktestStrategy,
            KeyReversalUpBacktestStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "KeyReversalUpBacktestStrategy",
                "KeyReversalUpBacktestStrategyConfig",
            ],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
        )


# --- KRStrategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
from collections import deque  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.key_reversal_up_backtest import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
KRStrategy = strategy_module.KeyReversalUpBacktestStrategy
CONFIG_CLS = strategy_module.KeyReversalUpBacktestStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "key-reversal-up-backtest"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
           {"stop_loss_pips": 1e-7}, {"take_profit_pips": 1e-7},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pips"]


# --- KRStrategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, KRStrategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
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
        result = getattr(KRStrategy, SIZE_METHOD)(stub, 100.0)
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
            KRStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = KRStrategy(_config())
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
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds








# --- Anchor exit / latch behaviour (stubbed engine) ----------------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _kbar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _kstub(*, long=False, pending=False, anchor=None):
    calls = []
    state = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, lookback_bars=1,
                               take_profit_pips=20.0, stop_loss_pips=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        _bars=deque(maxlen=2), _entry_anchor=anchor, _exit_pending=False,
        _has_active_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    stub._latch_exit = MethodType(KRStrategy._latch_exit, stub)
    return stub, calls, state


def test_flat_signal_enters_once_and_same_side_signal_does_not_add():
    stub, calls, _ = _kstub()
    KRStrategy.on_bar(stub, _kbar(101.0, 99.0, 100.0))
    KRStrategy.on_bar(stub, _kbar(101.0, 98.0, 100.5))
    assert calls == [("enter", 100.5)] and stub._entry_anchor == 100.5
    stub, calls, _ = _kstub(long=True, anchor=100.0)
    stub._bars.append(_kbar(101.0, 99.0, 100.0))
    KRStrategy.on_bar(stub, _kbar(101.0, 98.0, 100.5))
    assert calls == [] and stub._entry_anchor == 100.5


def test_stop_clears_anchor_then_next_bar_closes_reduce_only_and_latches():
    stub, calls, state = _kstub(long=True, anchor=100.0)
    stub._bars.append(_kbar(101.0, 95.0, 100.0))
    KRStrategy.on_bar(stub, _kbar(100.5, 96.0, 99.0))
    assert stub._entry_anchor == 100.0 and calls == []
    # Touching anchor - stop_loss_pips (no new signal: close below the prior close).
    KRStrategy.on_bar(stub, _kbar(100.0, 90.0, 98.5))
    assert stub._entry_anchor is None and calls == []
    KRStrategy.on_bar(stub, _kbar(100.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still exposed or pending: keep closing, never enter.
    state["pending"] = True
    KRStrategy.on_bar(stub, _kbar(100.0, 80.0, 99.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    state["long"], state["pending"] = False, False
    KRStrategy.on_bar(stub, _kbar(100.0, 95.0, 96.0))
    assert stub._exit_pending is False


def test_restart_long_without_anchor_is_closed_via_latch():
    stub, calls, _ = _kstub(long=True, anchor=None)
    KRStrategy.on_bar(stub, _kbar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_pending_order_blocks_new_entry():
    stub, calls, _ = _kstub(pending=True)
    KRStrategy.on_bar(stub, _kbar(101.0, 99.0, 100.0))
    KRStrategy.on_bar(stub, _kbar(101.0, 98.0, 100.5))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
