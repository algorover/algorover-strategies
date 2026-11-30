import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_position_sizing_entry_candle_stop_ema_crossover import (
    DynamicPositionSizingEntryCandleStopEmaCrossover,
)
from strategies.dynamic_position_sizing_entry_candle_stop_ema_crossover import (
    DynamicPositionSizingEntryCandleStopEmaCrossoverConfig,
)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct(self):
        config = DynamicPositionSizingEntryCandleStopEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BNBUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BNBUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_period=10,
            slow_period=20,
            risk_amount=1000.0,
            warmup_days=1,
        )
        self.assertEqual(config.fast_period, 10)
        self.assertEqual(config.slow_period, 20)
        self.assertEqual(config.risk_amount, 1000.0)

    def test_signal_requires_crossover_and_bullish_candle(self):
        signal = DynamicPositionSizingEntryCandleStopEmaCrossover._is_long_signal
        self.assertTrue(
            signal(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                open_price=100.0,
                close=102.0,
            ),
        )
        self.assertFalse(
            signal(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                open_price=102.0,
                close=102.0,
            ),
        )

    def test_recommended_preset_is_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DynamicPositionSizingEntryCandleStopEmaCrossoverConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)

    def test_invalid_period_order_is_rejected(self):
        config = DynamicPositionSizingEntryCandleStopEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BNBUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BNBUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_period=20,
            slow_period=10,
        )
        with self.assertRaisesRegex(ValueError, "fast_period"):
            DynamicPositionSizingEntryCandleStopEmaCrossover(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dynamic_position_sizing_entry_candle_stop_ema_crossover import (  # noqa: E402
    strategy as strategy_module,
)
from strategies.dynamic_position_sizing_entry_candle_stop_ema_crossover.strategy import (  # noqa: E402
    risk_size_multiplier,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
Strategy = DynamicPositionSizingEntryCandleStopEmaCrossover


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, multiplier=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if multiplier is None:
            result = Strategy._quantity(stub, 100.0)
        else:
            result = Strategy._quantity(stub, 100.0, size_multiplier=multiplier)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(order_fraction=0.2, max_total_exposure_fraction=0.24,
                        max_equivalent_leverage=5.0)
    one = _size(stub)
    event = _event(capsys)
    stub.config.leverage = 3.0
    three = _size(stub)
    _event(capsys)
    assert one == pytest.approx(100000.0 * 0.2 / (100.0 * 2.0), abs=0.01)
    assert three == pytest.approx(3 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-position-sizing-entry-candle-stop-ema-crossover"


def test_risk_multiplier_is_bounded_and_scales_the_budget(capsys):
    assert risk_size_multiplier(risk_amount=1000.0, close=100.0, low=99.0,
                                budget_notional=80000.0) == 1.0
    half = risk_size_multiplier(risk_amount=1000.0, close=100.0, low=97.5, budget_notional=80000.0)
    assert half == pytest.approx(0.5)
    assert risk_size_multiplier(risk_amount=1000.0, close=100.0, low=100.0,
                                budget_notional=80000.0) is None
    stub = _sizing_stub()
    full = _size(stub)
    _event(capsys)
    assert _size(stub, multiplier=half) == pytest.approx(full / 2, abs=0.01)
    _event(capsys)
    # An out-of-range multiplier can never exceed the order_fraction budget.
    assert _size(stub, multiplier=50.0) == pytest.approx(full, abs=0.01)
    _event(capsys)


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


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, stop=0.0, signal=False):
    calls = []
    state = {"pending": pending, "signal": signal}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR, _stop_price=stop,
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        _exit_pending=False,
        _advance=lambda **kw: calls.append(("advance",)) or state["signal"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda close, low: calls.append(("enter", close, low)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_candle_low_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, stop=95.0)
    Strategy.on_bar(stub, _market_bar(96.0, 97.0, 95.01, 96.0))
    assert calls == [("advance",)]
    Strategy.on_bar(stub, _market_bar(96.0, 97.0, 95.0, 96.0))
    assert calls[1:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("advance",)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_long_without_known_stop_is_closed():
    stub, calls, _ = _bar_stub(long=True, stop=0.0, signal=True)
    Strategy.on_bar(stub, _market_bar(96.0, 97.0, 95.0, 96.0))
    assert ("close", INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(99.0, 101.0, 98.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(99.0, 101.0, 98.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0, 98.0)


def test_signal_while_long_updates_stop_without_adding():
    stub, calls, _ = _bar_stub(long=True, stop=90.0, signal=True)
    Strategy.on_bar(stub, _market_bar(99.0, 101.0, 98.0, 100.0))
    assert stub._stop_price == 98.0
    assert not [c for c in calls if c[0] in ("enter", "close")]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicPositionSizingEntryCandleStopEmaCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.97},
    {"max_total_exposure_fraction": 1.5},
    {"fast_period": 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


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
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
