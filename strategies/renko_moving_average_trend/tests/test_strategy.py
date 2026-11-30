import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.renko_moving_average_trend import (
    RenkoMovingAverageTrend,
    RenkoMovingAverageTrendConfig,
)
from strategies.renko_moving_average_trend.strategy import (
    bar_exit_reason,
    crossover_signal,
    minute_in_session,
)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RenkoMovingAverageTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=22,
            take_profit_ticks=300,
            stop_loss_ticks=200,
            trailing_stop_ticks=200,
            trailing_offset_ticks=0,
            session_start=300,
            session_end=960,
        )
        strategy = RenkoMovingAverageTrend(config)
        self.assertEqual(strategy.config.ema_period, 22)
        self.assertEqual(strategy.config.take_profit_ticks, 300)
        self.assertEqual(strategy.config.stop_loss_ticks, 200)
        self.assertEqual(strategy.config.trailing_stop_ticks, 200)
        self.assertEqual(strategy.config.trailing_offset_ticks, 0)

    def test_crossover_signal_preserves_direction(self) -> None:
        self.assertEqual(crossover_signal(99.0, 100.0, 101.0, 100.5), "long")
        self.assertEqual(crossover_signal(101.0, 100.0, 99.0, 99.5), "short")
        self.assertIsNone(crossover_signal(101.0, 100.0, 102.0, 101.0))

    def test_session_is_start_inclusive_and_end_exclusive(self) -> None:
        self.assertTrue(minute_in_session(300, 300, 960))
        self.assertTrue(minute_in_session(959, 300, 960))
        self.assertFalse(minute_in_session(960, 300, 960))

    def test_fixed_tick_exits_and_zero_trailing_offset(self) -> None:
        reason, peak = bar_exit_reason(
            side="long",
            entry_price=100.0,
            high=103.0,
            low=99.0,
            price_increment=0.01,
            take_profit_ticks=300,
            stop_loss_ticks=200,
            trailing_stop_ticks=200,
            trailing_offset_ticks=0,
            peak_price=100.0,
        )
        self.assertEqual(reason, "take_profit")
        self.assertEqual(peak, 103.0)

    def test_trailing_exit_requires_activation_and_offset(self) -> None:
        reason, peak = bar_exit_reason(
            side="short",
            entry_price=100.0,
            high=99.0,
            low=97.0,
            price_increment=0.01,
            take_profit_ticks=0,
            stop_loss_ticks=0,
            trailing_stop_ticks=200,
            trailing_offset_ticks=100,
            peak_price=100.0,
        )
        self.assertEqual(reason, "trailing_stop")
        self.assertEqual(peak, 97.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RenkoMovingAverageTrendConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertLess(config.session_start, config.session_end)

    def test_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "renko_moving_average_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, RenkoMovingAverageTrend)
        self.assertIs(resolved.config_cls, RenkoMovingAverageTrendConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.renko_moving_average_trend import strategy as strategy_module  # noqa: E402
from strategies.renko_moving_average_trend.strategy import RenkoMovingAverageTrend, RenkoMovingAverageTrendConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = RenkoMovingAverageTrend._qty(stub, 100.0)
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
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    return RenkoMovingAverageTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_ticks": 0},
    {"take_profit_ticks": -1},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RenkoMovingAverageTrend(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RenkoMovingAverageTrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("renko_moving_average_trend", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RenkoMovingAverageTrend
    assert descriptor.config_cls is RenkoMovingAverageTrendConfig


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, take_profit_ticks=300,
                               stop_loss_ticks=200, trailing_stop_ticks=200, trailing_offset_ticks=0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0, _stopping=False,
        _position_side=None, _peak_price=None,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_exit_triggered", "_set_position", "_latch_exit", "_is_flat", "_clear_position_state"):
        setattr(stub, name, MethodType(getattr(RenkoMovingAverageTrend, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close))


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal="long")
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signal="short")
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    state.update(positions=[], long=False)
    RenkoMovingAverageTrend.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._pending_entry_side is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal="short")
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    RenkoMovingAverageTrend.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal="short")
    RenkoMovingAverageTrend.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], long=False, pending=True)
    RenkoMovingAverageTrend.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_tick_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=1000.0)
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(1001.0, 980.5, 990.0))
    assert calls == []
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(1001.0, 979.9, 990.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_tick_stop_runs_before_pending_check_and_blocks_reversal():
    stub, calls, _ = _bar_stub(short=True, pending=True, signal="long", avg_px_open=1000.0)
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(1020.1, 999.0, 1010.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry_side is None


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_with_record_rebuilds_levels_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=500.0)
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(519.0, 499.0, 510.0))
    assert calls == [] and stub._position_side == "short"
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(520.0, 499.0, 510.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    RenkoMovingAverageTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
