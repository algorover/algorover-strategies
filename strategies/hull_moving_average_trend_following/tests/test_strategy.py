from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.hull_moving_average_trend_following import HullMovingAverageTrendFollowingStrategy
from strategies.hull_moving_average_trend_following import HullMovingAverageTrendFollowingStrategyConfig
from strategies.hull_moving_average_trend_following.strategy import _HullMovingAverage
from strategies.hull_moving_average_trend_following.strategy import _WeightedMovingAverage
from strategies.hull_moving_average_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
Strategy_ = HullMovingAverageTrendFollowingStrategy


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = HullMovingAverageTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = HullMovingAverageTrendFollowingStrategy(self.config)

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.hull_moving_average_trend_following as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [HullMovingAverageTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [HullMovingAverageTrendFollowingStrategy])

    def test_source_defaults_are_preserved(self) -> None:
        self.assertEqual(self.config.hull_period, 16)
        self.assertEqual(self.config.order_fraction, 1.0)
        self.assertEqual(self.config.warmup_days, 4)

    def test_weighted_moving_average_uses_newest_value_as_heaviest(self) -> None:
        indicator = _WeightedMovingAverage(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertAlmostEqual(indicator.update(3.0), 14.0 / 6.0)

    def test_hull_moving_average_matches_source_formula(self) -> None:
        indicator = _HullMovingAverage(4)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]
        self.assertEqual(values[:4], [None, None, None, None])
        self.assertAlmostEqual(values[4], 5.0)

    def test_advance_signals_hma_direction(self) -> None:
        directions = [self.strategy._advance(float(value)) for value in range(1, 22)]
        self.assertEqual(directions[:19], [0] * 19)
        self.assertEqual(directions[19:], [1, 1])

    def test_flat_hma_has_no_direction(self) -> None:
        directions = [self.strategy._advance(100.0) for _ in range(21)]
        self.assertEqual(directions, [0] * 21)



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
        result = Strategy_._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "hull-moving-average-trend-following"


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


def _bar_stub(*, long=False, short=False, pending=False, direction=1,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda close: direction,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


@pytest.mark.parametrize("direction, side", [(1, OrderSide.BUY), (-1, OrderSide.SELL)])
def test_flat_signal_enters_directly(direction, side):
    stub, calls, _ = _bar_stub(direction=direction)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", side, 100.0)]


def test_open_position_is_closed_and_never_reversed_on_same_bar():
    stub, calls, _ = _bar_stub(short=True, direction=1, avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._exit_pending is False


def test_pending_orders_block_entry():
    stub, calls, _ = _bar_stub(pending=True, direction=1)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_loss_boundary_long_and_short_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, direction=0, avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False
    calls.clear()
    Strategy_.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    short, short_calls, _ = _bar_stub(short=True, direction=0, avg_px_open=100.0)
    Strategy_.on_bar(short, _market_bar(109.99, 99.0, 105.0))
    assert short._exit_pending is False
    Strategy_.on_bar(short, _market_bar(110.0, 99.0, 105.0))
    assert short_calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert short._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], direction=0)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_cached_average_entry():
    stub, calls, _ = _bar_stub(short=True, direction=1, avg_px_open=200.0)
    Strategy_.on_bar(stub, _market_bar(220.0, 199.0, 210.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, direction=1)
    stub._exit_pending = True
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HullMovingAverageTrendFollowingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy_(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    venues = [preset["backtest"]["venues"]["BINANCE"]] + [
        v for variant in preset["backtest"]["venue_variants"].values()
        for v in variant["venues"].values()
    ]
    for venue in venues:
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
