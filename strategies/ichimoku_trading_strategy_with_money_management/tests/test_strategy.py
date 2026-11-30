import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_trading_strategy_with_money_management import (
    IchimokuTradingStrategyWithMoneyManagement,
    IchimokuTradingStrategyWithMoneyManagementConfig,
)
from strategies.ichimoku_trading_strategy_with_money_management.strategy import (
    _evaluate_signals,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = IchimokuTradingStrategyWithMoneyManagementConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            tenkan_period=9,
            kijun_period=26,
            span_b_period=52,
            chikou_offset=26,
            senkou_offset=26,
            warmup_days=80,
        )
        strategy = IchimokuTradingStrategyWithMoneyManagement(config)
        self.assertEqual(strategy.config.span_b_period, 52)
        self.assertEqual(strategy.config.senkou_offset, 26)

    def test_bullish_signal_matches_source_conditions(self) -> None:
        state = _evaluate_signals(
            close=110.0,
            previous_close=100.0,
            tenkan=108.0,
            kijun=106.0,
            senkou_a=105.0,
            senkou_b=103.0,
            cloud_top=104.0,
            atr=3.0,
        )
        self.assertTrue(state.enter_long)
        self.assertFalse(state.exit_bearish)

    def test_bearish_or_legs_preserve_pine_precedence(self) -> None:
        state = _evaluate_signals(
            close=99.0,
            previous_close=98.0,
            tenkan=104.0,
            kijun=100.0,
            senkou_a=105.0,
            senkou_b=103.0,
            cloud_top=98.0,
            atr=2.0,
        )
        self.assertFalse(state.enter_long)
        self.assertTrue(state.exit_bearish)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = IchimokuTradingStrategyWithMoneyManagementConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.span_b_period)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ichimoku_trading_strategy_with_money_management import strategy as strategy_module
from strategies.ichimoku_trading_strategy_with_money_management.strategy import _SignalState

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")
STRATEGY = IchimokuTradingStrategyWithMoneyManagement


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
        result = STRATEGY._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.0186 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ichimoku-trading-strategy-with-money-management"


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


HOLD = _SignalState(enter_long=False, exit_bearish=False)
ENTER = _SignalState(enter_long=True, exit_bearish=False)
BEARISH = _SignalState(enter_long=False, exit_bearish=True)


def _bar_stub(*, long=False, short=False, pending=False, state=HOLD, avg_px_open=100.0,
              open_positions=None, kijun=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions,
           "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _kijun=SimpleNamespace(value=kijun),
        _advance=lambda bar: state,
        _has_pending=lambda: box["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_entry_reference"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, box


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_signal_enters_long():
    stub, calls, _ = _bar_stub(state=ENTER)
    STRATEGY.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", 100.0)]


def test_seven_percent_loss_uses_actual_average_entry_and_latches():
    stub, calls, box = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY.on_bar(stub, _market_bar(93.0))
    assert calls == []
    STRATEGY.on_bar(stub, _market_bar(92.99))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_loss_exit_rebuilt_after_restart_without_state():
    # No in-memory entry state: the reference is the cache position avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, state=None)
    STRATEGY.on_bar(stub, _market_bar(185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_bearish_signal_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, state=BEARISH)
    STRATEGY.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_or_short_position_without_long_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY.on_bar(stub, _market_bar(100.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(short=True, state=ENTER)
    STRATEGY.on_bar(stub2, _market_bar(100.0))
    assert ("close", INSTRUMENT, True) in calls2 and not [c for c in calls2 if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, box = _bar_stub(pending=True, state=ENTER)
    stub._exit_pending = True
    STRATEGY.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    box["pending"] = False
    STRATEGY.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_no_entry_while_orders_pending():
    stub, calls, _ = _bar_stub(pending=True, state=ENTER)
    STRATEGY.on_bar(stub, _market_bar(100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IchimokuTradingStrategyWithMoneyManagementConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy 1 ETH at the median ETHUSDT daily close 1860.57 (2026-05-22..2026-08-20).
    assert strategy.config.order_fraction == pytest.approx(1860.57 / 100000.0, abs=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False


if __name__ == "__main__":
    unittest.main()
