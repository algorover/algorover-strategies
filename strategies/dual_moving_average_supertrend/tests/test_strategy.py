import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_supertrend import (
    DualMovingAverageSupertrend,
    DualMovingAverageSupertrendConfig,
)
from strategies.dual_moving_average_supertrend.strategy import (
    _entry_signal,
    _FmzSupertrend,
    _HigherTimeframe,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, minute: int) -> Bar:
    timestamp = minute * 60 * 1_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageSupertrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000.0,
            order_fraction=0.1,
            fast_length=12,
            slow_length=26,
            signal_length=9,
            main_timeframe_minutes=120,
            supertrend_factor=1.0,
            atr_period=1,
            take_profit_ticks=500,
            stop_loss_ticks=400,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.take_profit_ticks, 500)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMovingAverageSupertrendConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)

    def test_higher_timeframe_completes_on_boundary(self) -> None:
        aggregate = _HigherTimeframe(120)
        self.assertIsNone(aggregate.update(_bar(self.bar_type, 101, 99, 100, 5)))
        completed = aggregate.update(_bar(self.bar_type, 112, 98, 110, 120))
        self.assertEqual(completed, (112.0, 98.0, 110.0))

    def test_supertrend_preserves_source_flip_direction(self) -> None:
        trend = _FmzSupertrend(1, 1.0)
        self.assertEqual(trend.update(101, 99, 100), 1)
        self.assertEqual(trend.update(91, 89, 90), -1)
        self.assertEqual(trend.update(111, 109, 110), 1)

    def test_entry_signal_preserves_direction_and_macd_filter(self) -> None:
        self.assertEqual(_entry_signal(1, -1, 1, 2.0, 1.0), 1)
        self.assertEqual(_entry_signal(-1, 1, -1, -2.0, -1.0), -1)
        self.assertEqual(_entry_signal(1, -1, -1, 2.0, 1.0), 0)
        self.assertEqual(_entry_signal(-1, 1, -1, 0.0, -1.0), 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_supertrend",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageSupertrend)
        self.assertIs(descriptor.config_cls, DualMovingAverageSupertrendConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_moving_average_supertrend import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Strat = DualMovingAverageSupertrend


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
        result = Strat._quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-supertrend"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    cfg = _sizing_stub().config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(_sizing_stub(), **kwargs) is None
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


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=0, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_ticks=500, stop_loss_ticks=400),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_exit_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strat, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    Strat.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    Strat.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    Strat.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Strat.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_tick_stop_from_actual_entry_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strat.on_bar(stub, _market_bar(101.0, 96.01, 97.0))
    assert calls == []
    Strat.on_bar(stub, _market_bar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_tick_stop_and_unknown_position_exit():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strat.on_bar(stub, _market_bar(104.0, 99.0, 103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    Strat.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=1)
    stub._exit_pending = True
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strat.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    return DualMovingAverageSupertrendConfig(**{**_preset()["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {"fast_length": 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMovingAverageSupertrend(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMovingAverageSupertrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
