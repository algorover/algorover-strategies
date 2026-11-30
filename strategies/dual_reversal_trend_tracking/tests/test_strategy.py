import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_reversal_trend_tracking import (
    DualReversalTrendTracking,
    DualReversalTrendTrackingConfig,
)
from strategies.dual_reversal_trend_tracking.strategy import _DualReversalSignal


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DualReversalTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            period=14,
            trade_reverse=False,
        )
        strategy = DualReversalTrendTracking(config)
        self.assertEqual(config.length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertEqual(config.period, 14)
        self.assertFalse(config.trade_reverse)
        self.assertIsInstance(strategy, DualReversalTrendTracking)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DualReversalTrendTrackingConfig(
            **{
                **strategy_payload,
                "instrument_id": InstrumentId.from_str(strategy_payload["instrument_id"]),
                "bar_type": BarType.from_str(strategy_payload["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertGreater(config.warmup_days, 0)

    def test_bullish_agreement_and_disagreement_flattening(self) -> None:
        signal = _DualReversalSignal(3, 1, 3, 50.0, 2, False)
        values = [(10.0, 0.0, 5.0), (10.0, 0.0, 6.0), (10.0, 0.0, 7.0), (10.0, 0.0, 8.0)]
        for high, low, close in values:
            self.assertEqual(signal.update(high, low, close), 0)
        self.assertEqual(signal.update(20.0, 0.0, 11.0), 1)
        self.assertEqual(signal.update(20.0, 0.0, 6.0), 0)

    def test_bearish_agreement_and_trade_reverse(self) -> None:
        normal = _DualReversalSignal(3, 1, 3, 50.0, 2, False)
        reverse = _DualReversalSignal(3, 1, 3, 50.0, 2, True)
        values = [(20.0, 10.0, 15.0), (20.0, 10.0, 14.0), (20.0, 10.0, 13.0), (20.0, 10.0, 12.0), (20.0, 0.0, 9.0)]
        normal_result = reverse_result = 0
        for high, low, close in values:
            normal_result = normal.update(high, low, close)
            reverse_result = reverse.update(high, low, close)
        self.assertEqual(normal_result, -1)
        self.assertEqual(reverse_result, 1)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_reversal_trend_tracking import strategy as strategy_module
from strategies.dual_reversal_trend_tracking.strategy import DualReversalTrendTracking, DualReversalTrendTrackingConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = DualReversalTrendTracking._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    return DualReversalTrendTrackingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualReversalTrendTracking(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        _advance=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip"):
        setattr(stub, name, MethodType(getattr(DualReversalTrendTracking, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    DualReversalTrendTracking.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualReversalTrendTracking.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    DualReversalTrendTracking.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualReversalTrendTracking.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    DualReversalTrendTracking.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualReversalTrendTracking.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_latches_and_blocks_same_side_until_stance_changes():
    stub, calls, state = _bar_stub(long=True, signal=1, avg_px_open=100.0)
    DualReversalTrendTracking.on_bar(stub, _market_bar(100.5, 95.01, 98.0))
    assert calls == []
    DualReversalTrendTracking.on_bar(stub, _market_bar(100.5, 95.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._blocked_signal == 1
    state.update(positions=[], long=False)
    DualReversalTrendTracking.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    stub._advance = lambda bar: -1
    DualReversalTrendTracking.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert calls[-1] == ("enter", OrderSide.SELL, 98.5) and stub._blocked_signal == 0


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualReversalTrendTracking.on_bar(stub, _market_bar(104.99, 99.0, 101.0))
    assert calls == []
    DualReversalTrendTracking.on_bar(stub, _market_bar(105.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=1)
    DualReversalTrendTracking.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_neutral_state_clears_block_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signal=0)
    stub._blocked_signal = 1
    DualReversalTrendTracking.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._blocked_signal == 0


def test_same_side_stance_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    DualReversalTrendTracking.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualReversalTrendTracking(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
