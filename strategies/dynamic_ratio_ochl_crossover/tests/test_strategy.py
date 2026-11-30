from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_ratio_ochl_crossover.strategy import DynamicRatioOCHLCrossoverConfig
from strategies.dynamic_ratio_ochl_crossover.strategy import ExitReason
from strategies.dynamic_ratio_ochl_crossover.strategy import HigherTimeframeRange
from strategies.dynamic_ratio_ochl_crossover.strategy import SignalDirection
from strategies.dynamic_ratio_ochl_crossover.strategy import crossover_direction
from strategies.dynamic_ratio_ochl_crossover.strategy import first_exit_reason
from strategies.dynamic_ratio_ochl_crossover.strategy import ratio_ochl_value


class DynamicRatioOCHLCrossoverTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DynamicRatioOCHLCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            resolution1_minutes=600,
            resolution2_minutes=1440,
            stop_loss_ticks=500,
            take_profit_ticks=2500,
            recursive=False,
            strategy_enabled=True,
            warmup_days=2,
        )

        self.assertEqual(config.resolution1_minutes, 600)
        self.assertEqual(config.resolution2_minutes, 1440)
        self.assertEqual(config.stop_loss_ticks, 500)
        self.assertEqual(config.take_profit_ticks, 2500)
        self.assertFalse(config.recursive)

    def test_previous_higher_timeframe_range_is_delayed_without_lookahead(self) -> None:
        ranges = HigherTimeframeRange(duration_minutes=10)
        minute = 60 * 1_000_000_000

        self.assertIsNone(ranges.update(3 * minute, 12.0, 10.0))
        self.assertIsNone(ranges.update(9 * minute, 13.0, 9.0))
        self.assertEqual(ranges.update(12 * minute, 15.0, 11.0), (13.0, 9.0))
        self.assertEqual(ranges.update(18 * minute, 14.0, 8.0), (13.0, 9.0))

    def test_ratio_ochl_recurrence_preserves_recursive_switch(self) -> None:
        non_recursive = ratio_ochl_value(100.0, 106.0, 102.0, 110.0, 90.0, False)
        recursive = ratio_ochl_value(100.0, 106.0, 102.0, 110.0, 90.0, True)

        self.assertAlmostEqual(non_recursive, 103.2)
        self.assertAlmostEqual(recursive, 102.8)

    def test_crossovers_preserve_source_direction(self) -> None:
        self.assertIs(crossover_direction(9.0, 10.0, 11.0, 10.0), SignalDirection.LONG)
        self.assertIs(crossover_direction(11.0, 10.0, 9.0, 10.0), SignalDirection.SHORT)
        self.assertIsNone(crossover_direction(11.0, 10.0, 12.0, 10.0))

    def test_tick_exits_and_intrabar_order_match_source_model(self) -> None:
        self.assertIs(
            first_exit_reason(
                SignalDirection.LONG,
                100.0,
                100.0,
                126.0,
                94.0,
                0.01,
                500,
                2500,
            ),
            ExitReason.STOP_LOSS,
        )
        self.assertIs(
            first_exit_reason(
                SignalDirection.SHORT,
                100.0,
                100.0,
                106.0,
                74.0,
                0.01,
                500,
                2500,
            ),
            ExitReason.STOP_LOSS,
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DynamicRatioOCHLCrossoverConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.resolution1_minutes, config.resolution2_minutes)
        self.assertGreaterEqual(config.warmup_days * 1440, config.resolution2_minutes)
        self.assertGreaterEqual(config.stop_loss_ticks, 0)
        self.assertGreaterEqual(config.take_profit_ticks, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dynamic_ratio_ochl_crossover import strategy as strategy_module  # noqa: E402
from strategies.dynamic_ratio_ochl_crossover.strategy import DynamicRatioOCHLCrossover  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL")
Strategy = DynamicRatioOCHLCrossover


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
        result = Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub()
    stub.config.leverage = 2.0
    two = _size(stub)
    event = _event(capsys)
    stub.config.leverage = 10.0
    ten = _size(stub)
    _event(capsys)
    assert two == pytest.approx(10000.0 * 2.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert ten == pytest.approx(5 * two, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-ratio-ochl-crossover"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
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


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, open=_num(open_), high=_num(high), low=_num(low),
                           close=_num(close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, record=True,
              direction=None, enabled=True):
    calls = []
    position = SimpleNamespace(is_long=long, avg_px_open=avg_px_open)
    state = {"positions": [position] if ((long or short) and record) else [],
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(price_increment=_num(0.01)),
        fast_value=1.0, slow_value=1.0,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_ticks=500,
                               take_profit_ticks=2500, strategy_enabled=enabled),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_values=lambda bar: None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda d, price: calls.append(("enter", d, price)),
    )
    for name in ("_source_risk_hit", "_latch_exit", "_is_flat", "_enter_or_reverse",
                 "_close_position"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _with_direction(direction):
    return patch.object(strategy_module, "crossover_direction", return_value=direction)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, avg_px_open=100.0)
    with _with_direction(SignalDirection.LONG):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (SignalDirection.LONG, 100.5)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", SignalDirection.LONG, 100.5)


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state = _bar_stub(short=True, avg_px_open=100.0)
    with _with_direction(SignalDirection.LONG):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, avg_px_open=100.0)
    with _with_direction(SignalDirection.LONG):
        Strategy.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.5))
    state2["positions"] = []
    state2["pending"] = True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_tick_stop_closes_reduce_only_from_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    with _with_direction(None):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 95.01, 96.0))
    assert calls == []
    with _with_direction(SignalDirection.SHORT):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_exits_run_while_strategy_disabled():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, enabled=False)
    with _with_direction(None):
        Strategy.on_bar(stub, _market_bar(100.0, 105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    with _with_direction(None):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    with _with_direction(SignalDirection.LONG):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    with _with_direction(SignalDirection.LONG):
        Strategy.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", SignalDirection.LONG, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicRatioOCHLCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"take_profit_ticks": -1},
    {"resolution1_minutes": 2000},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_zero_stop_ticks_rejected():
    with pytest.raises(Exception):
        Strategy(_config(stop_loss_ticks=0))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    # Source 100% of balance allocation: leverage x order_fraction = 1.0.
    assert cfg.leverage * cfg.order_fraction == pytest.approx(1.0)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
