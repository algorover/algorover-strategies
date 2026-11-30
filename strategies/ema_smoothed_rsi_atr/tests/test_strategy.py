import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_smoothed_rsi_atr import EmaSmoothedRsiAtr, EmaSmoothedRsiAtrConfig
from strategies.ema_smoothed_rsi_atr.strategy import crossed_rsi_levels


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaSmoothedRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length=14,
            smoothing_length=14,
            atr_length=14,
            atr_multiplier=1.0,
        )
        strategy = EmaSmoothedRsiAtr(config)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.smoothing_length, 14)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 1.0)
        self.assertIsInstance(strategy, EmaSmoothedRsiAtr)

    def test_crosses_both_source_levels_in_both_directions(self) -> None:
        self.assertEqual(crossed_rsi_levels(29.0, 31.0), (True, False))
        self.assertEqual(crossed_rsi_levels(69.0, 71.0), (True, False))
        self.assertEqual(crossed_rsi_levels(31.0, 29.0), (False, True))
        self.assertEqual(crossed_rsi_levels(71.0, 69.0), (False, True))
        self.assertEqual(crossed_rsi_levels(50.0, 60.0), (False, False))

    def test_atr_uses_true_range_seed_and_wilder_smoothing(self) -> None:
        config = EmaSmoothedRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_length=3,
        )
        strategy = EmaSmoothedRsiAtr(config)
        strategy._update_atr(high=11.0, low=9.0, close=10.0)
        strategy._update_atr(high=13.0, low=10.0, close=12.0)
        strategy._update_atr(high=12.5, low=8.0, close=9.0)
        self.assertAlmostEqual(strategy._atr_value or 0.0, (2.0 + 3.0 + 4.5) / 3.0)
        strategy._update_atr(high=11.0, low=8.0, close=10.0)
        self.assertAlmostEqual(strategy._atr_value or 0.0, (((2.0 + 3.0 + 4.5) / 3.0) * 2 + 3.0) / 3.0)

    def test_brackets_are_symmetric_and_directional(self) -> None:
        config = EmaSmoothedRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_multiplier=1.5,
        )
        strategy = EmaSmoothedRsiAtr(config)
        strategy._set_bracket(entry=100.0, atr=4.0, long=True)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (94.0, 106.0))
        strategy._set_bracket(entry=100.0, atr=4.0, long=False)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (106.0, 94.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = EmaSmoothedRsiAtrConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            rsi_length=strategy_values["rsi_length"],
            smoothing_length=strategy_values["smoothing_length"],
            atr_length=strategy_values["atr_length"],
            atr_multiplier=strategy_values["atr_multiplier"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.rsi_length + config.smoothing_length)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_smoothed_rsi_atr import strategy as strategy_module
from strategies.ema_smoothed_rsi_atr.strategy import EmaSmoothedRsiAtr, EmaSmoothedRsiAtrConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-smoothed-rsi-atr"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = EmaSmoothedRsiAtr._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    from nautilus_trader.model.data import BarType as _BarType
    from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return EmaSmoothedRsiAtrConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaSmoothedRsiAtr(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0007623)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for name in ("atr_multiplier",):
        assert definitions[name]["constraints"]["minimum"] > 0


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, atr=4.0, bracket=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _atr_value=atr,
        _stop_price=bracket[0] if bracket else 0.0,
        _take_profit_price=bracket[1] if bracket else 0.0,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_bracket_ready", "_rebuild_bracket", "_bracket_hit",
                 "_set_bracket", "_clear_bracket", "_open"):
        setattr(stub, name, MethodType(getattr(EmaSmoothedRsiAtr, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, state = _bar_stub(short=True, signals=(True, False), bracket=(110.0, 90.0))
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0, 4.0)
    state["positions"] = []
    EmaSmoothedRsiAtr.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert (stub._stop_price, stub._take_profit_price) == (97.0, 105.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False), bracket=(110.0, 90.0))
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    EmaSmoothedRsiAtr.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False), bracket=(110.0, 90.0))
    EmaSmoothedRsiAtr.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    EmaSmoothedRsiAtr.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_bracket_stop_latches_reduce_only_close_without_reentry():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), bracket=(96.0, 104.0))
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(101.0, 95.9, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert not stub._bracket_ready()


def test_restart_position_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, atr=4.0)
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(103.0, 97.0, 100.0))
    assert calls == [] and (stub._stop_price, stub._take_profit_price) == (96.0, 104.0)
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_record_or_atr_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, atr=None)
    EmaSmoothedRsiAtr.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, _ = _bar_stub(pending=True, signals=(False, True))
    stub._exit_pending = True
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    EmaSmoothedRsiAtr.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert (stub._stop_price, stub._take_profit_price) == (104.0, 96.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"atr_multiplier": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaSmoothedRsiAtr(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
