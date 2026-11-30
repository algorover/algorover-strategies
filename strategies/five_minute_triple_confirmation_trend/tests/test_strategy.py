import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.five_minute_triple_confirmation_trend import FiveMinuteTripleConfirmationTrend
from strategies.five_minute_triple_confirmation_trend import FiveMinuteTripleConfirmationTrendConfig
from strategies.five_minute_triple_confirmation_trend import strategy as strategy_module
from strategies.five_minute_triple_confirmation_trend.strategy import confirmed_signal
from strategies.five_minute_triple_confirmation_trend.strategy import crossed_above
from strategies.five_minute_triple_confirmation_trend.strategy import crossed_below


class FiveMinuteTripleConfirmationTrendTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = FiveMinuteTripleConfirmationTrendConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            rsi_length=14,
            volume_ma_length=20,
            atr_length=14,
            risk_reward=2.0,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = FiveMinuteTripleConfirmationTrend(config)
        self.assertEqual(int(strategy.config.fast_length), 9)
        self.assertEqual(int(strategy.config.slow_length), 21)
        self.assertEqual(float(strategy.config.risk_reward), 2.0)

    def test_cross_helpers_preserve_strict_direction(self):
        self.assertTrue(crossed_above(2.0, 2.0, 3.0, 2.0))
        self.assertTrue(crossed_below(2.0, 2.0, 1.0, 2.0))
        self.assertFalse(crossed_above(3.0, 2.0, 4.0, 2.0))
        self.assertFalse(crossed_below(1.0, 2.0, 0.0, 2.0))

    def test_confirmed_signal_requires_every_source_filter(self):
        long_signal, short_signal = confirmed_signal(True, False, 55.0, True, False, 190.0, 100.0, 1.8, True)
        self.assertEqual((long_signal, short_signal), (True, False))
        long_signal, short_signal = confirmed_signal(False, True, 45.0, False, True, 190.0, 100.0, 1.8, False)
        self.assertEqual((long_signal, short_signal), (False, True))
        self.assertEqual(confirmed_signal(True, False, 55.0, True, False, 180.0, 100.0, 1.8, True), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = FiveMinuteTripleConfirmationTrendConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{key: value for key, value in values.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertLess(int(config.fast_length), int(config.slow_length))
        self.assertLess(int(config.macd_fast_length), int(config.macd_slow_length))
        self.assertLess(int(config.obv_fast_length), int(config.obv_slow_length))
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(int(config.warmup_days), 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.five_minute_triple_confirmation_trend as package

        self.assertEqual(
            package.__all__,
            ["FiveMinuteTripleConfirmationTrend", "FiveMinuteTripleConfirmationTrendConfig"],
        )



# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
CLS = FiveMinuteTripleConfirmationTrend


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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


class _Px:
    def __init__(self, value):
        self.value = value

    def as_double(self):
        return self.value


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_Px(high), low=_Px(low), close=_Px(close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               atr_multiplier=1.5, risk_reward=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_reversal=None, _stop_price=None, _target_price=None,
        _advance=lambda bar: (signals[0], signals[1], 1.0),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_protective_level_hit",
                 "_set_protective_levels", "_prepare_entry"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_reversal == (OrderSide.BUY, 100.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._pending_reversal = (OrderSide.BUY, 100.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    state["positions"] = []
    stub._has_pending_orders = lambda: True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_percent_stop_from_average_entry_closes_long_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.0, 95.01, 96.0))
    assert calls == []
    stub._advance = lambda bar: (False, True, 1.0)  # an opposite signal must not flip
    CLS.on_bar(stub, _market_bar(97.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_reversal is None


def test_short_percent_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.99, 103.5, 104.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(105.0, 103.5, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_atr_level_hit_still_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    stub._stop_price, stub._target_price = 99.0, 110.0
    CLS.on_bar(stub, _market_bar(100.5, 98.9, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # Fresh instance: no ATR levels or latch state; the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(196.0, 190.5, 195.0))
    assert not [c for c in calls if c[0] == "close"]
    CLS.on_bar(stub, _market_bar(196.0, 190.0, 195.0))
    assert ("close", INSTRUMENT, True) in calls


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FiveMinuteTripleConfirmationTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_length": 21},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
