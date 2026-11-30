import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_reversion import DualMovingAverageReversion
from strategies.dual_moving_average_reversion import DualMovingAverageReversionConfig
from strategies.dual_moving_average_reversion.strategy import ohlc4
from strategies.dual_moving_average_reversion.strategy import order_levels
from strategies.dual_moving_average_reversion.strategy import simple_average


class DualMovingAverageReversionTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertEqual(
            __import__(
                "strategies.dual_moving_average_reversion",
                fromlist=["__all__"],
            ).__all__,
            ["DualMovingAverageReversion", "DualMovingAverageReversionConfig"],
        )
        self.assertTrue(issubclass(DualMovingAverageReversionConfig, StrategyConfig))
        self.assertTrue(issubclass(DualMovingAverageReversion, Strategy))

    def test_source_defaults_with_explicit_config(self) -> None:
        config = DualMovingAverageReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            initial_capital=100.0,
            order_fraction=0.1,
        )
        self.assertEqual(config.opening_period, 3)
        self.assertEqual(config.closing_period, 3)
        self.assertEqual(config.closing_multiplier, 1.0)
        self.assertEqual(config.long_shift, 0.96)
        self.assertEqual(config.short_shift, 1.04)
        self.assertEqual(config.stop_loss_pct, 10.0)

    def test_ohlc4_sma_and_default_levels(self) -> None:
        prices = (
            ohlc4(90.0, 110.0, 80.0, 100.0),
            ohlc4(100.0, 120.0, 90.0, 110.0),
            ohlc4(110.0, 130.0, 100.0, 120.0),
        )
        average = simple_average(prices, 3)
        self.assertEqual(average, 105.0)
        self.assertEqual(
            order_levels(average, average, 1.0, 0.96, 1.04),
            (100.8, 109.2, 105.0),
        )
        self.assertIsNone(simple_average(prices[:2], 3))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        DualMovingAverageReversionConfig(**strategy)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_reversion",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageReversion)
        self.assertIs(descriptor.config_cls, DualMovingAverageReversionConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_moving_average_reversion import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strat = DualMovingAverageReversion


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                           make_qty=lambda raw, round_down: int(raw * 100) / 100)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
                           instrument=_instrument())


def _snap(equity, gross=0.0, reserved=0.0):
    return SimpleNamespace(current_equity=equity, current_gross_exposure=gross,
                           reserved_open_order_exposure=reserved)


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _snap(equity or stub.config.initial_capital, gross, reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Strat._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _events(capsys) -> list[dict]:
    return [json.loads(line.removeprefix("EDGE_EVENT "))
            for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    events = _events(capsys)
    assert one == pytest.approx(100.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100.0 * 2.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert [e["event"] for e in events] == ["order_sizing.approved"] * 2
    assert events[0]["strategy_slug"] == "dual-moving-average-reversion"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    cfg = _sizing_stub().config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(_sizing_stub(), **kwargs) is None
    event = _events(capsys)[-1]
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


def _quote_stub(net=0.0, **overrides):
    orders = []
    cfg = {**_preset()["strategy"], **overrides}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=SimpleNamespace(net_position=lambda i: net),
        cache=object(), instrument=_instrument(), _last_sizing_reserved=0.0,
    )
    stub._submit_limit = lambda side, qty, price, reduce_only=False: (
        orders.append((side, qty, price, reduce_only)) or True)
    for name in ("_quantity", "_open_leg", "_place_quotes"):
        setattr(stub, name, MethodType(getattr(Strat, name), stub))
    return stub, orders


def test_same_event_second_leg_counts_first_leg_as_reserved(capsys):
    stub, orders = _quote_stub()
    snaps = [_snap(100.0), _snap(100.0)]  # snapshot has not observed the first leg yet
    with patch.object(strategy_module, "account_exposure_snapshot", side_effect=snaps):
        stub._place_quotes(96.0, 104.0, 100.0, 100.0)
    events = _events(capsys)
    assert [o[:1] + o[3:] for o in orders] == [(OrderSide.BUY, False), (OrderSide.SELL, False)]
    first_notional = orders[0][1] * 96.0 * 2.0
    assert events[0]["context"]["reserved_open_order_exposure"] == 0.0
    assert events[1]["context"]["reserved_open_order_exposure"] == pytest.approx(first_notional)


def test_same_event_leg_already_observed_is_not_double_counted(capsys):
    stub, orders = _quote_stub()
    qty = 100.0 * 0.1 / (100.0 * 2.0)
    first_notional = int(qty * 100) / 100 * 96.0 * 2.0
    snaps = [_snap(100.0), _snap(100.0, reserved=first_notional)]
    with patch.object(strategy_module, "account_exposure_snapshot", side_effect=snaps):
        stub._place_quotes(96.0, 104.0, 100.0, 100.0)
    events = _events(capsys)
    assert len(orders) == 2
    assert events[1]["context"]["reserved_open_order_exposure"] == pytest.approx(first_notional)


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    cfg = _sizing_stub().config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(_sizing_stub(max_equivalent_leverage=cfg.leverage * cfg.max_total_exposure_fraction), reserved=leg) is not None
    assert _size(_sizing_stub(max_equivalent_leverage=cfg.leverage * cfg.max_total_exposure_fraction), reserved=2 * leg) is None
    events = _events(capsys)
    assert events[0]["event"] == "order_sizing.approved"
    assert events[1]["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_reversal_splits_reduce_only_close_and_sizes_target_with_open_gross(capsys):
    stub, orders = _quote_stub(net=0.05)
    gross = 0.05 * 100.0 * 2.0
    with patch.object(strategy_module, "account_exposure_snapshot",
                      return_value=_snap(100.0, gross=gross)):
        stub._place_quotes(96.0, 104.0, 100.0, 100.0)
    assert orders[0] == (OrderSide.SELL, 0.05, 100.0, True)
    assert orders[1][0] == OrderSide.SELL and orders[1][3] is False
    assert orders[1][1] == pytest.approx(0.05)  # target only, never target plus position
    event = _events(capsys)[-1]
    assert event["context"]["current_gross_exposure"] == gross


def test_reversal_opening_rejected_when_open_side_fills_the_cap(capsys):
    stub, orders = _quote_stub(net=-1.0)
    cap = 100.0 * stub.config.max_equivalent_leverage
    with patch.object(strategy_module, "account_exposure_snapshot",
                      return_value=_snap(100.0, gross=cap)):
        stub._place_quotes(96.0, 104.0, 100.0, 100.0)
    assert orders == [(OrderSide.BUY, 1.0, 100.0, True)]
    assert _events(capsys)[-1]["error"]["code"] == "order_sizing_exposure_limit_exceeded"


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    num = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, open=num(close), high=num(high), low=num(low),
                           close=num(close))


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, opening_period=1,
                               closing_period=1, closing_multiplier=1.0, long_shift=0.96,
                               short_shift=1.04, stop_loss_pct=10.0),
        prices=[], portfolio=SimpleNamespace(is_net_long=lambda i: long,
                                             is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_quote=None,
        _has_pending=lambda: state["pending"],
        _bar_source=lambda bar: bar.close.as_double(),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _place_quotes=lambda *plan: calls.append(("quote",) + plan),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strat, name), stub))
    return stub, calls, state


def test_stale_quotes_replaced_only_after_cancel_confirmed():
    stub, calls, state = _bar_stub(pending=True)
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT)]
    Strat.on_order_canceled(stub, object())
    assert calls == [("cancel", INSTRUMENT)]
    state["pending"] = False
    Strat.on_order_canceled(stub, object())
    assert calls[-1] == ("quote", 96.0, 104.0, 100.0, 100.0)
    assert stub._pending_quote is None


def test_stop_loss_boundary_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strat.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("quote", 91.2, 98.8, 95.0, 95.0)]
    Strat.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_and_unknown_position_exit():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strat.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    Strat.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending_and_places_no_quotes():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "quote"]
    Strat.on_order_canceled(stub, object())
    assert not [c for c in calls if c[0] == "quote"]
    state["pending"] = False
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "quote"


def _config(**overrides):
    return DualMovingAverageReversionConfig(**{**_preset()["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMovingAverageReversion(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMovingAverageReversion(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert 2 * strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
