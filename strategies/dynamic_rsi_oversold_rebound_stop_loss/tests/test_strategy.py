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

from strategies.dynamic_rsi_oversold_rebound_stop_loss import (
    DynamicRsiOversoldReboundStopLoss,
    DynamicRsiOversoldReboundStopLossConfig,
)
from strategies.dynamic_rsi_oversold_rebound_stop_loss import strategy as strategy_module
from strategies.dynamic_rsi_oversold_rebound_stop_loss.strategy import evaluate_signals

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DynamicRsiOversoldReboundStopLoss
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicRsiOversoldReboundStopLossConfig(**cfg)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicRsiOversoldReboundStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            rsi_length=8,
            rsi_threshold=28.0,
            stop_loss_percent=5.0,
            max_entries=2,
        )
        strategy = DynamicRsiOversoldReboundStopLoss(config)
        self.assertEqual(strategy.config.rsi_length, 8)
        self.assertEqual(strategy.config.max_entries, 2)

    def test_signal_direction_and_previous_high_exit(self):
        self.assertEqual(evaluate_signals(27.9, 28.0, 99.0, 100.0), (True, False))
        self.assertEqual(evaluate_signals(28.0, 28.0, 101.0, 100.0), (False, True))
        self.assertEqual(evaluate_signals(20.0, 28.0, 101.0, 100.0), (True, True))

    def test_default_preset_is_loadable_and_consistent(self):
        config = _config()
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.rsi_length)
        self.assertFalse(hasattr(config, "fixed_quantity"))


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = CLS._quantity(stub, 100.0)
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
    base = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(base, abs=0.01)
    assert two == pytest.approx(2 * base, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-rsi-oversold-rebound-stop-loss"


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


def test_bounded_pyramid_last_leg_approved_next_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    # max_entries - 1 legs filled: the last allowed leg still fits the envelope.
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # All legs filled or reserved: a further leg is rejected by the exposure cap.
    assert _size(stub, gross=leg * (cfg.max_entries - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


class _Rsi:
    def __init__(self, value):
        self.value = value
        self.initialized = True

    def update_raw(self, close):
        pass


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close))


def _bar_stub(*, long=False, pending=False, rsi=20.0, entries=0, reference=100.0,
              previous_high=200.0, open_positions=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": open_positions if open_positions is not None
             else ([SimpleNamespace(avg_px_open=100.0)] if long else [])}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_percent=5.0,
                               max_entries=2, rsi_threshold=28.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _rsi=_Rsi(rsi), _previous_high=previous_high,
        _stop_reference=reference if long else None, _entry_count=entries, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )

    def _enter_long(price):
        calls.append(("enter", OrderSide.BUY, price))
        return True

    stub._enter_long = _enter_long
    for name in ("_stop_hit", "_latch_exit", "_close_position"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flat_buy_signal_enters_and_sets_stop_reference():
    stub, calls, _ = _bar_stub()
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._entry_count == 1 and stub._stop_reference == 100.0


def test_pyramid_last_allowed_leg_submits_and_next_is_blocked():
    stub, calls, _ = _bar_stub(long=True, entries=1, reference=100.0)
    CLS.on_bar(stub, _market_bar(99.0, 96.0, 97.0))
    assert calls == [("enter", OrderSide.BUY, 97.0)] and stub._entry_count == 2
    CLS.on_bar(stub, _market_bar(98.0, 95.0, 96.0))
    assert calls == [("enter", OrderSide.BUY, 97.0)]
    # The stop reference still refreshes at the cap, as in the source.
    assert stub._stop_reference == 96.0


def test_pending_order_blocks_further_leg():
    stub, calls, _ = _bar_stub(long=True, entries=1, pending=True)
    CLS.on_bar(stub, _market_bar(99.0, 96.0, 97.0))
    assert calls == []


def test_stop_boundary_latches_reduce_only_close_until_flat():
    stub, calls, state = _bar_stub(long=True, entries=2, reference=100.0, rsi=50.0)
    CLS.on_bar(stub, _market_bar(99.0, 95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_count == 0 and stub._stop_reference is None
    # Close still pending: keep latched and never enter, even on a buy signal.
    state["long"] = False
    state["pending"] = True
    stub._rsi.value = 20.0
    CLS.on_bar(stub, _market_bar(99.0, 94.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(99.0, 94.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.0)


def test_close_break_exit_closes_actual_position_reduce_only():
    stub, calls, _ = _bar_stub(long=True, entries=1, rsi=50.0, previous_high=100.0)
    CLS.on_bar(stub, _market_bar(103.0, 100.5, 102.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_without_reference_uses_average_entry_or_exits():
    stub, calls, _ = _bar_stub(long=True, entries=1, rsi=50.0)
    stub._stop_reference = None
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(long=True, entries=1, rsi=50.0, open_positions=[])
    stub2._stop_reference = None
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    CLS.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_entries": 3},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
    {"rsi_threshold": 60.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for v in variant["venues"].values():
            assert v["default_leverage"] == strategy.config.leverage
            assert v["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy 2 ETH at the 2026-05-22..08-19 median close 1860.175 on 10000 x 1.
    assert strategy.config.order_fraction == pytest.approx(0.372, abs=1e-3)
    assert (strategy.config.order_fraction * strategy.config.max_entries
            <= strategy.config.max_total_exposure_fraction <= 1)
    assert manifest["taxonomy"]["directionality"] == "long_only"
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
