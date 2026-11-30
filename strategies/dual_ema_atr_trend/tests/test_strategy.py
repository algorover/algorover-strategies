from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_ema_atr_trend as package
from strategies.dual_ema_atr_trend.strategy import DualEmaAtrTrend
from strategies.dual_ema_atr_trend.strategy import DualEmaAtrTrendConfig
from strategies.dual_ema_atr_trend.strategy import ExitState
from strategies.dual_ema_atr_trend.strategy import evaluate_exit
from strategies.dual_ema_atr_trend.strategy import filtered_signal
from strategies.dual_ema_atr_trend.strategy import next_atr_trail
from strategies.dual_ema_atr_trend.strategy import next_ema


class DualEmaAtrTrendTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = DualEmaAtrTrendConfig(
            instrument_id=InstrumentId.from_str("DOGEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("DOGEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.bandwidth, 8.0)
        self.assertEqual(config.atr_multiplier, 1.0)
        self.assertEqual(config.atr_length, 20)
        self.assertEqual(config.ema_fast_length, 10)
        self.assertEqual(config.ema_slow_length, 50)
        self.assertTrue(config.use_heikin)
        self.assertEqual(config.trail_step, 10.0)
        self.assertEqual(config.trail_offset, 10.0)
        self.assertEqual(config.take_profit_points, 100.0)

    def test_ema_and_atr_trail_match_source_recurrences(self):
        self.assertEqual(next_ema(None, 100.0, 10), 100.0)
        self.assertAlmostEqual(next_ema(100.0, 110.0, 10), 101.81818181818181)
        self.assertEqual(
            next_atr_trail(
                source=100.0,
                previous_source=99.0,
                previous_trail=None,
                loss=5.0,
            ),
            95.0,
        )
        self.assertEqual(
            next_atr_trail(
                source=112.0,
                previous_source=110.0,
                previous_trail=100.0,
                loss=5.0,
            ),
            107.0,
        )
        self.assertEqual(
            next_atr_trail(
                source=88.0,
                previous_source=90.0,
                previous_trail=100.0,
                loss=5.0,
            ),
            93.0,
        )

    def test_filtered_signal_preserves_strict_direction(self):
        self.assertEqual(
            filtered_signal(
                source=106.0,
                previous_source=99.0,
                trail=101.0,
                previous_trail=100.0,
                fast_ema=105.0,
                slow_ema=103.0,
            ),
            (True, False),
        )
        self.assertEqual(
            filtered_signal(
                source=94.0,
                previous_source=101.0,
                trail=99.0,
                previous_trail=100.0,
                fast_ema=95.0,
                slow_ema=97.0,
            ),
            (False, True),
        )
        self.assertEqual(
            filtered_signal(
                source=100.0,
                previous_source=99.0,
                trail=100.0,
                previous_trail=100.0,
                fast_ema=101.0,
                slow_ema=99.0,
            ),
            (False, False),
        )

    def test_trailing_exit_uses_ticks_and_limit_uses_price(self):
        triggered, state = evaluate_exit(
            is_long=True,
            entry_price=100.0,
            high=101.5,
            low=101.0,
            limit_price=200.0,
            tick_size=0.1,
            trail_step=10.0,
            trail_offset=2.0,
            state=ExitState(),
        )
        self.assertTrue(triggered)
        self.assertTrue(state.active)
        self.assertEqual(state.favorable_price, 101.5)

        triggered, _ = evaluate_exit(
            is_long=False,
            entry_price=100.0,
            high=99.0,
            low=98.0,
            limit_price=98.5,
            tick_size=0.1,
            trail_step=10.0,
            trail_offset=10.0,
            state=ExitState(),
        )
        self.assertTrue(triggered)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualEmaAtrTrendConfig(**values)

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_slow_length)

    def test_package_exports_and_discovery(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DualEmaAtrTrendConfig])
        self.assertEqual(strategies, [DualEmaAtrTrend])
        self.assertIsNotNone(resolve_strategy(
            "dual_ema_atr_trend", strategies_root=Path(__file__).resolve().parents[2],
        ))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_ema_atr_trend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = DualEmaAtrTrend._order_quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-ema-atr-trend"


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


def _bar_stub(*, long=False, short=False, pending=False, signal=(False, False),
              avg_px_open=100.0, open_positions=None, protective=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "signal": signal}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR, _limit_price=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0,
                               take_profit_points=100.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: (*state["signal"], bar.close.as_double()),
        _sync_position=lambda bar, is_long, is_short: None,
        _protective_exit_triggered=lambda bar, is_long, is_short: protective,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse_or_enter"):
        setattr(stub, name, MethodType(getattr(DualEmaAtrTrend, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=(True, False))
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrTrend.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    DualEmaAtrTrend.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrTrend.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DualEmaAtrTrend.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrTrend.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    state2["pending"] = True
    DualEmaAtrTrend.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, signal=(True, False))
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualEmaAtrTrend.on_bar(stub2, _market_bar(104.99, 99.0, 104.0))
    assert calls2 == []
    DualEmaAtrTrend.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None  # stop suppresses the reversal entry


def test_source_protective_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, protective=True, signal=(False, True))
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    DualEmaAtrTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualEmaAtrTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.3},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualEmaAtrTrend(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualEmaAtrTrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 1860.175 / 10000.0, abs=0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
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
