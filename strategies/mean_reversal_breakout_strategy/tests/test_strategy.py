from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.mean_reversal_breakout_strategy.strategy import MeanReversalBreakout
from strategies.mean_reversal_breakout_strategy.strategy import MeanReversalBreakoutConfig
from strategies.mean_reversal_breakout_strategy.strategy import _PineDipSignal


class MeanReversalBreakoutTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = MeanReversalBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            dipness=2.0,
            smoothing_period=10,
            exit_after_bars=20,
        )

        self.assertEqual(config.dipness, 2.0)
        self.assertEqual(config.smoothing_period, 10)
        self.assertEqual(config.exit_after_bars, 20)
        self.assertEqual(config.atr_period, 20)

    def test_signal_matches_crossunder_direction(self) -> None:
        signal = _PineDipSignal(atr_period=2, smoothing_period=2, dipness=1.0)

        self.assertFalse(signal.update(11.0, 10.0, 10.5))
        self.assertFalse(signal.update(12.0, 11.0, 11.5))
        self.assertFalse(signal.update(13.0, 12.0, 12.5))
        self.assertTrue(signal.update(7.0, 6.0, 6.5))

    def test_signal_does_not_reverse_crossunder_direction(self) -> None:
        signal = _PineDipSignal(atr_period=2, smoothing_period=2, dipness=1.0)

        self.assertFalse(signal.update(11.0, 10.0, 10.5))
        self.assertFalse(signal.update(10.0, 9.0, 9.5))
        self.assertFalse(signal.update(9.0, 8.0, 8.5))
        self.assertFalse(signal.update(13.0, 12.0, 12.5))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MeanReversalBreakoutConfig(**strategy_values)

        self.assertGreater(config.smoothing_period, 0)
        self.assertGreater(config.exit_after_bars, 0)
        self.assertGreaterEqual(config.warmup_days * 24, config.atr_period + config.smoothing_period)
        self.assertEqual(
            str(config.bar_type),
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(
            str(config.instrument_id),
            payload["backtest"]["markets"][0]["instrument_id"],
        )

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "mean_reversal_breakout_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, MeanReversalBreakout)
        self.assertIs(descriptor.config_cls, MeanReversalBreakoutConfig)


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

from strategies.mean_reversal_breakout_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MeanReversalBreakout
CONFIG_CLS = strategy_module.MeanReversalBreakoutConfig
SIZE_METHOD = "_qty"
SLUG = "mean-reversal-breakout-strategy"
LEGACY_NOTIONAL = 0.95
INVALID = [{"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 0.9},
           {"max_total_exposure_fraction": 1.5}, {"order_fraction": 1.2}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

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

from collections import deque  # noqa: E402

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=False, history=(), avg_px_open=100.0,
              open_positions=None, exit_after_bars=3):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=5.0,
                               exit_after_bars=exit_after_bars),
        signal=SimpleNamespace(update=lambda h, l, c: signal),
        _signal_history=deque(history, maxlen=exit_after_bars + 1),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_dip_signal_enters():
    stub, calls, _ = _bar_stub(signal=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_delayed_signal_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, history=(True, False, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", True)]


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 95.01, 96.0))
    assert ("cancel",) not in calls and not _entries(calls)
    stub, calls, _ = _bar_stub(long=True, signal=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 95.0, 96.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert not _entries(calls)


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_restart_position_with_average_entry_keeps_percent_stop():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(200.0, 190.01, 195.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(200.0, 190.0, 195.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls) == [("enter", 100.0)]


def test_open_position_or_pending_order_blocks_another_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
