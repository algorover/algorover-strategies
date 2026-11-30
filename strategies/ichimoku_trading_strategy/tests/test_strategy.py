import ast
from collections import deque
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
import json
import unittest
from pathlib import Path

from strategies.ichimoku_trading_strategy.strategy import (
    IchimokuTradingStrategyConfig,
    evaluate_signal,
    required_bar_count,
)
from strategies.ichimoku_trading_strategy import strategy as strategy_module
from strategies.ichimoku_trading_strategy.strategy import IchimokuTradingStrategy, IchimokuTradingStrategyConfig

STRATEGY_CLASS = IchimokuTradingStrategy
CONFIG_CLASS = IchimokuTradingStrategyConfig
LEGACY_NOTIONAL_FRACTION = 1.0


PACKAGE_DIR = Path(__file__).parents[1]


class IchimokuTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = IchimokuTradingStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            conversion_period=20,
            base_period=60,
            leading_span_b_period=120,
            displacement=30,
            stoploss_percent=1.0,
            initial_capital=1000.0,
            order_fraction=1.0,
            warmup_days=20,
        )

        self.assertEqual(config.conversion_period, 20)
        self.assertEqual(config.base_period, 60)
        self.assertEqual(config.leading_span_b_period, 120)
        self.assertEqual(config.displacement, 30)
        self.assertEqual(config.stoploss_percent, 1.0)
        self.assertEqual(config.order_fraction, 1.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text(encoding="utf-8"))
        values = document["strategy"]
        config = IchimokuTradingStrategyConfig(**values)
        market = document["backtest"]["markets"][0]

        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)

    def test_required_history_covers_displaced_leading_span(self) -> None:
        count = required_bar_count(
            conversion_period=20,
            base_period=60,
            leading_span_b_period=120,
            displacement=30,
        )

        self.assertEqual(count, 181)

    def test_rising_market_produces_long_entry(self) -> None:
        closes = [float(value) for value in range(1, 30)]
        highs = [value + 0.5 for value in closes]
        lows = [value - 0.5 for value in closes]

        enter_long, close_long = evaluate_signal(
            highs,
            lows,
            closes,
            conversion_period=2,
            base_period=3,
            leading_span_b_period=4,
            displacement=2,
        )

        self.assertTrue(enter_long)
        self.assertFalse(close_long)

    def test_falling_latest_close_triggers_source_exit(self) -> None:
        closes = [float(value) for value in range(1, 30)] + [10.0]
        highs = [value + 0.5 for value in closes]
        lows = [value - 0.5 for value in closes]

        enter_long, close_long = evaluate_signal(
            highs,
            lows,
            closes,
            conversion_period=2,
            base_period=3,
            leading_span_b_period=4,
            displacement=2,
        )

        self.assertFalse(enter_long)
        self.assertTrue(close_long)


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = "HYPEUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"


def _bar_stub(*, long=False, pending=False, ready=False, avg_px_open=100.0, open_positions=None):
    calls = []
    state = {"positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if long else [])
             if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stoploss_percent=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bars=deque(maxlen=1 if ready else 5),
        _exit_pending=False,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(IchimokuTradingStrategy, name), stub))
    return stub, calls, state


def _market_bar(low):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low))


def test_stoploss_percent_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    IchimokuTradingStrategy.on_bar(stub, _market_bar(99.01))
    assert calls == []
    IchimokuTradingStrategy.on_bar(stub, _market_bar(99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_avg_px_open_without_stored_state():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    IchimokuTradingStrategy.on_bar(stub, _market_bar(198.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    IchimokuTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    IchimokuTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending_orders = lambda: False
    IchimokuTradingStrategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stoploss_percent": 0.05},
    {"stoploss_percent": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuTradingStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
