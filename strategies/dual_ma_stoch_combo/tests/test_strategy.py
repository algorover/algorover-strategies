from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ma_stoch_combo.strategy import DualMaStochCombo
from strategies.dual_ma_stoch_combo.strategy import DualMaStochComboConfig


class StrategyTests(unittest.TestCase):
    def test_source_defaults_from_explicit_config(self) -> None:
        config = DualMaStochComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma_period, 50)
        self.assertEqual(config.ema_period, 25)
        self.assertEqual(config.stoch_period, 20)
        self.assertEqual(config.smooth_k, 2)
        self.assertEqual(config.smooth_d, 2)
        self.assertEqual(config.long_threshold, 50.0)
        self.assertEqual(config.short_threshold, 80.0)

    def test_long_signal_preserves_source_direction(self) -> None:
        direction = DualMaStochCombo._signal_direction(
            previous_close=99.0,
            current_close=101.0,
            previous_ma=100.0,
            current_ma=100.0,
            previous_ema=98.0,
            current_ema=98.5,
            k=60.0,
            d=55.0,
            long_threshold=50.0,
            short_threshold=80.0,
        )
        self.assertEqual(direction, 1)

    def test_short_signal_preserves_source_direction(self) -> None:
        direction = DualMaStochCombo._signal_direction(
            previous_close=101.0,
            current_close=99.0,
            previous_ma=102.0,
            current_ma=101.5,
            previous_ema=100.0,
            current_ema=100.0,
            k=70.0,
            d=75.0,
            long_threshold=50.0,
            short_threshold=80.0,
        )
        self.assertEqual(direction, -1)

    def test_signal_requires_cross_and_strict_thresholds(self) -> None:
        direction = DualMaStochCombo._signal_direction(
            previous_close=101.0,
            current_close=102.0,
            previous_ma=100.0,
            current_ma=100.5,
            previous_ema=99.0,
            current_ema=99.5,
            k=50.0,
            d=60.0,
            long_threshold=50.0,
            short_threshold=80.0,
        )
        self.assertEqual(direction, 0)

    def test_stochastic_uses_source_high_low_window_and_smoothing(self) -> None:
        config = DualMaStochComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_period=3,
            ema_period=3,
            stoch_period=3,
            smooth_k=2,
            smooth_d=2,
        )
        strategy = DualMaStochCombo(config)
        values = [
            strategy._update_indicators(high=high, low=low, close=close)
            for high, low, close in (
                (10.0, 0.0, 5.0),
                (12.0, 2.0, 10.0),
                (14.0, 4.0, 7.0),
                (16.0, 6.0, 14.0),
                (18.0, 8.0, 9.0),
            )
        ]
        self.assertAlmostEqual(values[-1][2], 60.714285714285715)
        self.assertAlmostEqual(values[-1][3], 64.28571428571428)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy.pop("instrument_id"))
        bar_type = BarType.from_str(strategy.pop("bar_type"))
        config = DualMaStochComboConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_period)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(instrument_id))
        self.assertEqual(market["bar_type"], str(bar_type))

    def test_package_exports_and_discovery(self) -> None:
        import strategies.dual_ma_stoch_combo as package

        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [DualMaStochComboConfig])
        self.assertEqual(concrete_strategies, [DualMaStochCombo])
        descriptor = resolve_strategy(
            "dual_ma_stoch_combo",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualMaStochComboConfig)
        self.assertIs(descriptor.strategy_cls, DualMaStochCombo)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_ma_stoch_combo import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = DualMaStochCombo._quantity(stub, 100.0)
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
    # Legacy fixed 200 USDT order_cash == 100000 x 1.0 x 0.002.
    assert float(one) == pytest.approx(200.0 / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-ma-stoch-combo"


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


def _bar_stub(*, long=False, short=False, pending=False, direction=0,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _process_bar=lambda bar, trade: direction,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_apply_signal"):
        setattr(stub, name, MethodType(getattr(DualMaStochCombo, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(direction=-1)
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, direction=1)
    DualMaStochCombo.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    DualMaStochCombo.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, direction=-1)
    DualMaStochCombo.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DualMaStochCombo.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, direction=-1)
    DualMaStochCombo.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualMaStochCombo.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, direction=1)
    DualMaStochCombo.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == []


def test_long_stop_boundary_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry_without_reversal():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, direction=1)
    DualMaStochCombo.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, direction=1)
    stub._exit_pending = True
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualMaStochCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMaStochComboConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"long_threshold": 101.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMaStochCombo(_config(**overrides))


def test_preset_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMaStochCombo(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(200.0)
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
