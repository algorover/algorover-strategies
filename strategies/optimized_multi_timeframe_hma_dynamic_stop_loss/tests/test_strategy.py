from __future__ import annotations

from datetime import datetime
from datetime import timezone
import ast
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss import __all__
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss import strategy as strategy_module
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import (
    OptimizedMultiTimeframeHmaDynamicStopLoss,
    OptimizedMultiTimeframeHmaDynamicStopLossConfig,
)
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import HullCrossSignal
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import hull_moving_average
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import is_in_session
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import trailing_activation_price
from strategies.optimized_multi_timeframe_hma_dynamic_stop_loss.strategy import weighted_moving_average

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


class MovingAverageTest(unittest.TestCase):
    def test_weighted_moving_average_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_hma_uses_rounded_square_root_length(self) -> None:
        values = [float(index) for index in range(1, 50)]
        length = 30
        root_length = math.floor(math.sqrt(length) + 0.5)
        synthetic = []
        for end in range(len(values) - root_length + 1, len(values) + 1):
            half = weighted_moving_average(values[:end], length // 2)
            full = weighted_moving_average(values[:end], length)
            assert half is not None and full is not None
            synthetic.append(2.0 * half - full)
        self.assertAlmostEqual(
            hull_moving_average(values, length),
            weighted_moving_average(synthetic, root_length),
        )

    def test_cross_compares_current_hma_with_two_bars_ago(self) -> None:
        signal = HullCrossSignal(3)
        sides = [
            signal.update(value)
            for value in [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 5.0, 7.0]
        ]
        self.assertIn("LONG", sides)


class SessionTest(unittest.TestCase):
    def test_source_session_excludes_only_1700_to_1800_utc(self) -> None:
        self.assertTrue(is_in_session(datetime(2026, 1, 1, 16, 59, tzinfo=timezone.utc)))
        self.assertFalse(is_in_session(datetime(2026, 1, 1, 17, 0, tzinfo=timezone.utc)))
        self.assertTrue(is_in_session(datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)))


class TrailingStopTest(unittest.TestCase):
    def test_activation_distance_uses_instrument_ticks_in_trade_direction(self) -> None:
        self.assertEqual(trailing_activation_price(100.0, 0.1, 2, "LONG"), 100.2)
        self.assertEqual(trailing_activation_price(100.0, 0.1, 2, "SHORT"), 99.8)


class DiscoveryTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "optimized_multi_timeframe_hma_dynamic_stop_loss",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(len(__all__), 2)
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))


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
        result = OptimizedMultiTimeframeHmaDynamicStopLoss._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return OptimizedMultiTimeframeHmaDynamicStopLossConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = OptimizedMultiTimeframeHmaDynamicStopLoss(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



CLS = OptimizedMultiTimeframeHmaDynamicStopLoss
BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")
DAY = int(datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
BREAK = int(datetime(2026, 7, 1, 17, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _dbl(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, ts=DAY):
    return SimpleNamespace(bar_type=BAR, ts_event=ts, high=_dbl(high), low=_dbl(low), close=_dbl(close))


def _bar_stub(*, long=False, short=False, pending=False, side=None, direction="long",
              avg_px_open=100.0, record=True, session=True):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=avg_px_open)] if (record and (long or short)) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), session_active=session,
        clock=SimpleNamespace(utc_now=lambda: datetime.now(timezone.utc)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               strategy_direction=direction),
        signal=SimpleNamespace(update=lambda close: side),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, trailing_order_id=None,
        _has_pending=lambda: pending,
        _has_non_protective_orders=lambda: pending,
        _cancel_trailing_order=lambda: calls.append(("cancel_trailing",)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_apply_signal"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side="LONG", direction="all")
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("cancel_trailing",), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("LONG", 100.5)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = ("LONG", 100.5)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "LONG", 100.5)


def test_disallowed_direction_flattens_through_latch():
    stub, calls, _ = _bar_stub(long=True, side="SHORT", direction="long")
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_loss_pct_latches_reduce_only_close_at_exact_boundary():
    stub, calls, _ = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_trailing_order_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, direction="all")
    CLS.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_session_end_closes_and_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, side="LONG")
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=BREAK))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, side="LONG")
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = stub._has_non_protective_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 100.0)


def test_trailing_exit_is_reduce_only_and_sized_from_entry_fill():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, profit_activation_ticks=1,
                               trailing_offset_ticks=1),
        instrument=SimpleNamespace(price_increment=_dbl(0.1), make_price=lambda p: p),
        order_factory=SimpleNamespace(trailing_stop_market=lambda **kw: SimpleNamespace(
            client_order_id="T-1", **kw)),
        submit_order=submitted.append, trailing_order_id=None,
    )
    CLS._submit_trailing_exit(stub, "LONG", 100.0, 0.64)
    order = submitted[0]
    assert order.reduce_only is True and order.quantity == 0.64
    assert order.order_side == OrderSide.SELL and stub.trailing_order_id == "T-1"


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"strategy_direction": "sideways"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
