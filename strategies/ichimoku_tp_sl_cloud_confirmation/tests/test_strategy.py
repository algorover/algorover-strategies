from __future__ import annotations
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import (
    IchimokuTpSlCloudConfirmationStrategyConfig,
)
from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import donchian_midpoint
from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import (
    evaluate_ichimoku_signal,
)
from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import protective_exit
from strategies.ichimoku_tp_sl_cloud_confirmation import strategy as strategy_module
from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import IchimokuTpSlCloudConfirmationStrategy, IchimokuTpSlCloudConfirmationStrategyConfig

STRATEGY_CLASS = IchimokuTpSlCloudConfirmationStrategy
CONFIG_CLASS = IchimokuTpSlCloudConfirmationStrategyConfig
LEGACY_NOTIONAL_FRACTION = 0.186


class SignalTests(unittest.TestCase):
    def test_donchian_midpoint_uses_highest_high_and_lowest_low(self) -> None:
        self.assertEqual(
            donchian_midpoint([8.0, 12.0, 10.0], [5.0, 7.0, 6.0], 3),
            8.5,
        )

    def test_waits_for_displaced_cloud_history(self) -> None:
        signal = evaluate_ichimoku_signal(
            highs=[float(value + 2) for value in range(76)],
            lows=[float(value) for value in range(76)],
            closes=[float(value + 1) for value in range(76)],
            tenkan_period=9,
            kijun_period=26,
            senkou_b_period=52,
            chikou_offset=26,
            senkou_offset=26,
            wait_for_cloud=True,
        )
        self.assertIsNone(signal)

    def test_rising_series_produces_bullish_signal(self) -> None:
        signal = evaluate_ichimoku_signal(
            highs=[float(value + 2) for value in range(77)],
            lows=[float(value) for value in range(77)],
            closes=[float(value + 1) for value in range(77)],
            tenkan_period=9,
            kijun_period=26,
            senkou_b_period=52,
            chikou_offset=26,
            senkou_offset=26,
            wait_for_cloud=True,
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertTrue(signal.bullish)
        self.assertFalse(signal.bearish)


class ProtectiveExitTests(unittest.TestCase):
    def test_long_stop_uses_five_percent_source_default(self) -> None:
        self.assertEqual(
            protective_exit(
                is_long=True,
                average_entry=100.0,
                bar_high=101.0,
                bar_low=95.0,
                use_stop_loss=True,
                stop_loss_pct=5.0,
                use_take_profit=True,
                take_profit_pct=20.0,
            ),
            "STOP",
        )

    def test_short_take_profit_uses_twenty_percent_source_default(self) -> None:
        self.assertEqual(
            protective_exit(
                is_long=False,
                average_entry=100.0,
                bar_high=101.0,
                bar_low=80.0,
                use_stop_loss=True,
                stop_loss_pct=5.0,
                use_take_profit=True,
                take_profit_pct=20.0,
            ),
            "TAKE_PROFIT",
        )


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = IchimokuTpSlCloudConfirmationStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            tenkan_period=9,
            kijun_period=26,
            senkou_b_period=52,
            chikou_offset=26,
            senkou_offset=26,
            short_stop_loss_pct=5.0,
            long_stop_loss_pct=5.0,
            short_take_profit_pct=20.0,
            long_take_profit_pct=20.0,
        )
        self.assertEqual(config.tenkan_period, 9)
        self.assertEqual(config.kijun_period, 26)
        self.assertEqual(config.senkou_b_period, 52)
        self.assertEqual(config.chikou_offset, 26)
        self.assertEqual(config.senkou_offset, 26)
        self.assertEqual(config.short_stop_loss_pct, 5.0)
        self.assertEqual(config.long_stop_loss_pct, 5.0)
        self.assertEqual(config.short_take_profit_pct, 20.0)
        self.assertEqual(config.long_take_profit_pct, 20.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = IchimokuTpSlCloudConfirmationStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        required_days = config.senkou_b_period + config.senkou_offset - 1
        self.assertGreaterEqual(config.warmup_days, required_days)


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
        result = STRATEGY_CLASS._qty(stub, 100.0)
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return CONFIG_CLASS.parse(json.dumps(cfg))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLASS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
DAILY = "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _bar_stub(*, long=False, short=False, pending=False, signal=None, in_long_state=False,
              avg_px_open=100.0, open_positions=None):
    from strategies.ichimoku_tp_sl_cloud_confirmation.strategy import IchimokuSignal
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": DAILY}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _in_long_state=in_long_state,
        _append_bar=lambda bar: None,
        _current_signal=lambda: None if signal is None else IchimokuSignal(*signal),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side: calls.append(("enter", side)),
    )
    for name in ("_protective_exit_kind", "_latch_exit", "_is_flat", "_close_then_enter"):
        setattr(stub, name, MethodType(getattr(IchimokuTpSlCloudConfirmationStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low):
    return SimpleNamespace(bar_type=DAILY, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_state_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signal=(False, True), in_long_state=True)
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == OrderSide.SELL and stub._in_long_state is False
    IchimokuTpSlCloudConfirmationStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = OrderSide.SELL
    state["positions"] = []
    IchimokuTpSlCloudConfirmationStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL)


def test_long_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 96.01))
    assert calls == []
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_short_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0, signal=None)
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(208.0, 199.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_without_latch_or_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, signal=(True, False))
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(115.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._in_long_state = False
    stub._has_pending_orders = lambda: False
    IchimokuTpSlCloudConfirmationStrategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"use_long_stop_loss": False},
    {"use_short_stop_loss": False},
    {"long_stop_loss_pct": 0.05},
    {"short_stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuTpSlCloudConfirmationStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
