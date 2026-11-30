from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_trend.strategy import crossover_state
from strategies.dual_moving_average_trend.strategy import DualMovingAverageTrendConfig
from strategies.dual_moving_average_trend.strategy import protective_prices


class DualMovingAverageTrendTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualMovingAverageTrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_period=9,
            long_period=21,
            stop_loss_percent=1.0,
            take_profit_percent=1.0,
            warmup_days=21,
        )

        self.assertEqual(config.short_period, 9)
        self.assertEqual(config.long_period, 21)
        self.assertEqual(config.stop_loss_percent, 1.0)
        self.assertEqual(config.take_profit_percent, 1.0)

    def test_crossover_state_matches_pine_cross_functions(self) -> None:
        self.assertEqual(crossover_state(9.0, 9.0, 10.0, 9.0), (True, False))
        self.assertEqual(crossover_state(10.0, 10.0, 9.0, 10.0), (False, True))
        self.assertEqual(crossover_state(10.0, 9.0, 11.0, 10.0), (False, False))
        self.assertEqual(crossover_state(9.0, 10.0, 8.0, 9.0), (False, False))

    def test_protective_prices_preserve_source_percentages(self) -> None:
        stop_price, target_price = protective_prices(100.0, 1.0, 1.0)

        self.assertAlmostEqual(stop_price, 99.0)
        self.assertAlmostEqual(target_price, 101.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DualMovingAverageTrendConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.short_period, config.long_period)
        self.assertGreaterEqual(config.warmup_days, config.long_period)
        self.assertGreater(config.stop_loss_percent, 0.0)
        self.assertLess(config.stop_loss_percent, 100.0)
        self.assertGreater(config.take_profit_percent, 0.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dual_moving_average_trend import strategy as strategy_module  # noqa: E402
from strategies.dual_moving_average_trend.strategy import DualMovingAverageTrend  # noqa: E402
from strategies.dual_moving_average_trend.strategy import long_stop_breached  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = DualMovingAverageTrend._entry_quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.639246 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-trend"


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


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, cross=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "cross": cross}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_percent=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        previous_short=1.0, previous_long=1.0, entry_order_id="E", protective_order_ids={"P"},
        _exit_pending=False,
        short_sma=SimpleNamespace(initialized=True, value=1.0),
        long_sma=SimpleNamespace(initialized=True, value=1.0),
        _update_indicators=lambda close: None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(DualMovingAverageTrend, name), stub))
    return stub, calls, state


def _run(stub, bar, cross):
    with patch.object(strategy_module, "crossover_state", return_value=cross):
        DualMovingAverageTrend.on_bar(stub, bar)


def test_bar_stop_backup_uses_scaled_actual_average_entry():
    assert long_stop_breached(99.0, 100.0, 1.0)
    assert not long_stop_breached(99.01, 100.0, 1.0)
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, _market_bar(99.5, 100.0), (False, False))
    assert calls == []
    _run(stub, _market_bar(99.0, 99.5), (True, False))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.protective_order_ids == set()


def test_bearish_cross_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(100.0, 100.0), (False, True))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _run(stub, _market_bar(100.0, 100.0), (False, False))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar(100.0, 100.0), (True, False))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _run(stub, _market_bar(100.0, 100.0), (True, False))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    _run(stub, _market_bar(100.0, 101.0), (True, False))
    assert calls[-1] == ("enter", 101.0)


def test_bullish_cross_does_not_add_to_open_position():
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(100.0, 100.0), (True, False))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
    {"short_period": 21},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualMovingAverageTrend(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualMovingAverageTrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 BTC at the benchmark-window median close 63924.6.
    assert strategy.config.leverage * strategy.config.order_fraction * 100000.0 == pytest.approx(63924.6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
