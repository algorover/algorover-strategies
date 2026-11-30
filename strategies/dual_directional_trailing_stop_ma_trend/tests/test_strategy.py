import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_directional_trailing_stop_ma_trend import (
    DualDirectionalTrailingStopMaTrend,
    DualDirectionalTrailingStopMaTrendConfig,
)
from strategies.dual_directional_trailing_stop_ma_trend.strategy import _stop_prices


def _bar(close: float, timestamp: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 0.25:.2f}"),
        high=Price.from_str(f"{close + 1.00:.2f}"),
        low=Price.from_str(f"{close - 1.00:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class PackageTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.dual_directional_trailing_stop_ma_trend as package

        self.assertEqual(
            package.__all__,
            [
                "DualDirectionalTrailingStopMaTrend",
                "DualDirectionalTrailingStopMaTrendConfig",
            ],
        )

    def test_explicit_fmz_defaults_construct(self):
        config = DualDirectionalTrailingStopMaTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            atr_filter_length=9,
            atr_filter_sma_length=27,
            ema_filter_length=122,
            adx_length=18,
            adx_threshold=36.0,
            supertrend_atr_length=21,
            supertrend_factor=8.0,
            baseline_length=30,
            baseline_channel_multiplier=0.2,
            qqe_rsi_length=11,
            qqe_rsi_smoothing=9,
            qqe_factor=4.0,
            qqe_bollinger_length=42,
            qqe_bollinger_multiplier=0.27,
            qqe2_rsi_length=6,
            qqe2_rsi_smoothing=5,
            qqe2_factor=1.61,
            qqe2_threshold=3.0,
            stop_atr_length=14,
            stop_atr_multiplier=3.0,
            stop_percent=3.0,
            stop_lookback=30,
            reward_ratio=1.8,
            take_profit_quantity_pct=50.0,
            risk_per_trade_pct=3.0,
        )
        strategy = DualDirectionalTrailingStopMaTrend(config)
        self.assertIsInstance(strategy, DualDirectionalTrailingStopMaTrend)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualDirectionalTrailingStopMaTrendConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 1440, config.ema_filter_length)

    def test_atr_stop_and_reward_target_match_fmz_math(self):
        long_stop, long_target = _stop_prices(
            side="long",
            entry=100.0,
            atr=2.0,
            extreme=90.0,
            stop_loss_type="ATR",
            atr_multiplier=3.0,
            percent=3.0,
            reward_ratio=1.8,
        )
        short_stop, short_target = _stop_prices(
            side="short",
            entry=100.0,
            atr=2.0,
            extreme=110.0,
            stop_loss_type="ATR",
            atr_multiplier=3.0,
            percent=3.0,
            reward_ratio=1.8,
        )
        self.assertAlmostEqual(long_stop, 94.0)
        self.assertAlmostEqual(long_target, 110.8)
        self.assertAlmostEqual(short_stop, 106.0)
        self.assertAlmostEqual(short_target, 89.2)

    def test_synthetic_bars_warm_indicators_without_trading(self):
        config = DualDirectionalTrailingStopMaTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = DualDirectionalTrailingStopMaTrend(config)
        for index in range(220):
            cycle = (index % 40) - 20
            strategy._advance(_bar(1000.0 + cycle * 2.0, index + 1))
        self.assertIsNotNone(strategy._supertrend_direction)
        self.assertEqual(len(strategy._qqe_lines), config.qqe_bollinger_length)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_directional_trailing_stop_ma_trend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
CLS = DualDirectionalTrailingStopMaTrend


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
        result = CLS._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "dual-directional-trailing-stop-ma-trend"


def test_risk_multiplier_is_bounded_and_scales_quantity(capsys):
    stub = _sizing_stub(order_fraction=0.5, max_total_exposure_fraction=0.6)
    stub._size_multiplier = 0.25
    quantity = _size(stub)
    _event(capsys)
    assert quantity == pytest.approx(10000.0 * 0.5 * 0.25 / 200.0, abs=0.01)
    risk = SimpleNamespace(config=SimpleNamespace(risk_management_enabled=True, risk_per_trade_pct=3.0,
                                                  order_fraction=1.0), _pending_stop=99.0)
    assert CLS._risk_multiplier(risk, 100.0) == 1.0  # 3% / 1% = 3.0 capped at 1
    risk._pending_stop = 80.0
    assert CLS._risk_multiplier(risk, 100.0) == pytest.approx(0.15)
    risk._pending_stop = 100.0
    assert CLS._risk_multiplier(risk, 100.0) is None
    risk.config.risk_management_enabled = False
    risk._pending_stop = 80.0
    assert CLS._risk_multiplier(risk, 100.0) == 1.0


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


def _signals(long_entry=False, short_entry=False, long_rev=False, short_rev=False):
    return {"long_entry": long_entry, "short_entry": short_entry,
            "long_reversal": long_rev or long_entry, "short_reversal": short_rev or short_entry}


def _bar_stub(*, long=False, short=False, pending=False, signals=None,
              avg_px_open=100.0, open_positions=None, stop_price=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _pending_stop=None, _pending_target=None, _entry_atr=None,
        _stop_price=stop_price, _target_price=None, _take_profit_executed=False,
        _advance=lambda bar: signals if signals is not None else _signals(),
        _has_pending=lambda: state["pending"],
        _prepare_entry=lambda label, bar: calls.append(("prepare", label)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_backstop_hit", "_latch_exit", "_is_flat", "_manage_position",
                 "_activate_pending_protection", "_clear_protection"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_prepares_stop_and_goes_through_enter():
    stub, calls, _ = _bar_stub(signals=_signals(long_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("prepare", "long"), ("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=_signals(long_entry=True))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True), ("prepare", "long")]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=_signals(long_entry=True))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=_signals(long_entry=True))
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    state2["pending"] = True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_source_stop_latches_reduce_only_exit():
    stub, calls, _ = _bar_stub(long=True, stop_price=95.0, signals=_signals(short_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 94.9, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_backstop_boundary_uses_actual_average_entry_even_when_source_stop_disabled():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    stub.config.stop_loss_enabled = False
    CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(short, _market_bar(109.99, 99.0, 105.0))
    assert short_calls == []
    CLS.on_bar(short, _market_bar(110.0, 99.0, 105.0))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=_signals(long_entry=True))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualDirectionalTrailingStopMaTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"max_loss_pct": 0.05},
    {"max_loss_pct": 100.0},
    {"stop_loss_type": "Bogus"},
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["max_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
