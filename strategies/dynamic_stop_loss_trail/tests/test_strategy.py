import ast
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_stop_loss_trail import (
    DynamicStopLossTrailConfig,
    DynamicStopLossTrailStrategy,
)
from strategies.dynamic_stop_loss_trail import strategy as strategy_module
from strategies.dynamic_stop_loss_trail.strategy import _entry_signal, _within_entry_window

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
StrategyCls = DynamicStopLossTrailStrategy
CONFIG_CLS = DynamicStopLossTrailConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-stop-loss-trail"
LEGACY_NOTIONAL = 0.2
STOP_PARAMS = ("stop_loss_pct",)
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"order_fraction": 0.25, "max_entries": 5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _make_bar(
    close: float,
    *,
    index: int,
    high: float | None = None,
    low: float | None = None,
) -> Bar:
    base_timestamp = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    timestamp = base_timestamp + index * 86_400_000_000_000
    close_price = Price.from_str(f"{close:.4f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=close_price,
        high=Price.from_str(f"{(high if high is not None else close):.4f}"),
        low=Price.from_str(f"{(low if low is not None else close):.4f}"),
        close=close_price,
        volume=Quantity.from_str("10.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicStopLossTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            days_back=120,
            atr_length=14,
            sell_coeff=1.5,
            buy_coeff=1.2,
            initial_capital=1000.0,
            order_fraction=0.20,
            max_entries=5,
        )
        strategy = DynamicStopLossTrailStrategy(config)
        self.assertEqual(strategy.config.days_back, 120)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.sell_coeff, 1.5)
        self.assertEqual(strategy.config.buy_coeff, 1.2)
        self.assertEqual(strategy.config.order_fraction, 0.20)
        self.assertEqual(strategy.config.max_entries, 5)

    def test_strict_signal_direction_and_profitable_reversal(self):
        self.assertEqual(_entry_signal(103.0, 99.0, 101.0, 102.0, 98.0, None), OrderSide.BUY)
        self.assertIsNone(_entry_signal(102.0, 99.0, 101.0, 102.0, 98.0, None))
        self.assertEqual(_entry_signal(101.0, 97.0, 105.0, 102.0, 98.0, 100.0), OrderSide.SELL)
        self.assertIsNone(_entry_signal(101.0, 97.0, 100.0, 102.0, 98.0, 100.0))
        self.assertEqual(_entry_signal(103.0, 97.0, 105.0, 102.0, 98.0, 100.0), OrderSide.SELL)

    def test_days_back_window_is_inclusive(self):
        day_ns = 86_400_000_000_000
        now_ns = 200 * day_ns
        self.assertTrue(_within_entry_window(80 * day_ns, now_ns, 120))
        self.assertTrue(_within_entry_window(now_ns, now_ns, 120))
        self.assertFalse(_within_entry_window(80 * day_ns - 1, now_ns, 120))
        self.assertFalse(_within_entry_window(now_ns + 1, now_ns, 120))

    def test_lines_use_previous_close_and_previous_wilder_atr(self):
        strategy = DynamicStopLossTrailStrategy(
            DynamicStopLossTrailConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        levels = None
        for index in range(14):
            levels = strategy._advance(
                _make_bar(100.0, index=index, high=101.0, low=99.0),
            )
        self.assertIsNone(levels)
        levels = strategy._advance(
            _make_bar(100.0, index=14, high=103.0, low=97.0),
        )
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertAlmostEqual(levels[0], 102.4)
        self.assertAlmostEqual(levels[1], 97.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        config = DynamicStopLossTrailConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        market = payload["backtest"]["markets"][0]
        self.assertGreaterEqual(config.warmup_days, config.atr_length)
        self.assertGreater(config.buy_coeff, 0.0)
        self.assertGreater(config.sell_coeff, 0.0)
        self.assertLessEqual(config.order_fraction * config.max_entries, config.max_total_exposure_fraction)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_package_exports_and_local_discovery(self):
        self.assertTrue(issubclass(DynamicStopLossTrailConfig, StrategyConfig))
        self.assertTrue(issubclass(DynamicStopLossTrailStrategy, Strategy))
        descriptor = resolve_strategy(
            "dynamic_stop_loss_trail", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DynamicStopLossTrailConfig)
        self.assertIs(descriptor.strategy_cls, DynamicStopLossTrailStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(StrategyCls, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            StrategyCls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = StrategyCls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.2)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




def test_last_allowed_pyramid_add_succeeds_and_next_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, gross=leg * (cfg.max_entries - 1))
    assert float(last) == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_entries) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _day_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, ts_event=0, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, levels=(102.0, 98.0),
              avg_px_open=100.0, open_positions=None, entry_count=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, days_back=120,
                               max_entries=5),
        clock=SimpleNamespace(utc_now=lambda: datetime.fromtimestamp(0, timezone.utc)),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _entry_side=OrderSide.BUY if long else (OrderSide.SELL if short else None),
        _entry_count=entry_count, _average_entry_price=avg_px_open if long else None,
        _advance=lambda bar: levels,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(StrategyCls, name), stub))
    return stub, calls, state


def test_short_to_long_reversal_closes_first_and_opens_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    StrategyCls.on_bar(stub, _day_bar(103.0, 99.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"] = []
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_profitable_long_reverses_only_after_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0, entry_count=1)
    StrategyCls.on_bar(stub, _day_bar(101.0, 97.0, 105.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 105.0)
    state["positions"] = []
    state["pending"] = True
    StrategyCls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_max_entries_blocks_further_adds():
    stub, calls, _ = _bar_stub(long=True, entry_count=5)
    StrategyCls.on_bar(stub, _day_bar(103.0, 99.0, 101.0))
    assert calls == []
    stub, calls, _ = _bar_stub(long=True, entry_count=4)
    StrategyCls.on_bar(stub, _day_bar(103.0, 99.0, 101.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]


def test_long_stop_loss_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, entry_count=1)
    StrategyCls.on_bar(stub, _day_bar(103.0, 90.01, 95.0))
    assert calls == [("enter", OrderSide.BUY, 95.0)]  # 90.01 is above the 10% stop: signal add
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, entry_count=1)
    StrategyCls.on_bar(stub, _day_bar(103.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, levels=(200.0, 50.0))
    StrategyCls.on_bar(stub, _day_bar(109.99, 99.0, 104.0))
    assert calls == []
    StrategyCls.on_bar(stub, _day_bar(110.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    StrategyCls.on_bar(stub, _day_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    StrategyCls.on_bar(stub, _day_bar(103.0, 99.0, 101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    StrategyCls.on_bar(stub, _day_bar(103.0, 99.0, 101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 101.0)
