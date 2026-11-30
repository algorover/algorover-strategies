import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.pivot_ema_atr_trail_intraday_flip import (
    PivotEmaAtrTrailIntradayFlip,
    PivotEmaAtrTrailIntradayFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = PivotEmaAtrTrailIntradayFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = PivotEmaAtrTrailIntradayFlip(config)
        self.assertEqual(strategy.config.pivot_left, 10)

    def test_advance_numeric_path(self) -> None:
        config = PivotEmaAtrTrailIntradayFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            pivot_left=2,
            pivot_right=2,
            ema_length=5,
            atr_length=3,
        )
        strategy = PivotEmaAtrTrailIntradayFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(20):
            close += 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._atr.initialized)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.pivot_ema_atr_trail_intraday_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = PivotEmaAtrTrailIntradayFlip._qty(stub, 100.0)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return PivotEmaAtrTrailIntradayFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = PivotEmaAtrTrailIntradayFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"atr_long_factor": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        PivotEmaAtrTrailIntradayFlip(_config(**overrides))


INSTRUMENT = "ETHUSDT-PERP.BINANCE"


class _Px:
    def __init__(self, value):
        self._value = value

    def as_double(self):
        return self._value


def _mbar(bar_type, high, low, close, open_=None, ts=0, volume=10.0):
    return SimpleNamespace(bar_type=bar_type, ts_event=ts, ts_init=ts,
                           open=_Px(close if open_ is None else open_), high=_Px(high),
                           low=_Px(low), close=_Px(close), volume=_Px(volume))


def test_every_self_method_call_resolves():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
              and n.func.value.id == "self"}
    assert called and not [name for name in called if not hasattr(PivotEmaAtrTrailIntradayFlip, name)]

BAR = BarType.from_str(f"{INSTRUMENT}-1-HOUR-LAST-EXTERNAL")
TEN_UTC = 1_782_900_000 * 1_000_000_000  # 2026-07-01 10:00 UTC
TIMED_FLAT = TEN_UTC + (4 * 60 + 55) * 60 * 1_000_000_000  # 14:55 UTC


def _stub(*, long=False, short=False, pending=False, entry=100.0, long_stop=0.0, short_stop=0.0,
          upper=100.0, lower=90.0, ema=95.0, prev_high=99.0, prev_low=91.0):
    calls = []
    state = {"positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=_Px(0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_long_factor=3.0, atr_short_factor=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _pivots=SimpleNamespace(update=lambda c: None, _seeded=True, upper_price=upper,
                                lower_price=lower),
        _ema=SimpleNamespace(update_raw=lambda c: None, initialized=True, value=ema),
        _atr=SimpleNamespace(handle_bar=lambda b: None, initialized=True, value=1.0),
        _exit_pending=False, _deferred_entry=None, _long_stop=long_stop, _short_stop=short_stop,
        _prev_high=prev_high, _prev_low=prev_low,
        _strategy_entry=lambda: entry,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_clear_stops"):
        setattr(stub, name, MethodType(getattr(PivotEmaAtrTrailIntradayFlip, name), stub))
    return stub, calls, state


def test_trailing_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, long_stop=97.0)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 99.0, 96.0, 97.5, ts=TEN_UTC), trade=True)
    assert calls == [] and stub._long_stop == 97.0
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 98.0, 96.0, 97.0, ts=TEN_UTC), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_stop == 0.0


def test_restart_rebuilds_short_stop_from_average_fill():
    stub, calls, _ = _stub(short=True, entry=100.0)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.5, ts=TEN_UTC), trade=True)
    assert calls == [] and stub._short_stop == pytest.approx(103.0)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 103.5, 99.0, 103.0, ts=TEN_UTC), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_strategy_record_closes_through_latch():
    stub, calls, _ = _stub(long=True, entry=None)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.0, ts=TEN_UTC), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_timed_flat_uses_latch():
    stub, calls, _ = _stub(long=True, long_stop=90.0)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.0, ts=TIMED_FLAT), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_breakout_enters_only_when_flat():
    stub, calls, _ = _stub(long=True, long_stop=90.0)
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.5, ts=TEN_UTC), trade=True)
    assert calls == []
    stub, calls, _ = _stub()
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.5, ts=TEN_UTC), trade=True)
    assert calls == [("enter", OrderSide.BUY, 100.5)] and stub._long_stop == pytest.approx(97.5)


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.5, ts=TEN_UTC), trade=True)
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    PivotEmaAtrTrailIntradayFlip._advance(stub, _mbar(BAR, 101.0, 99.0, 100.5, ts=TEN_UTC), trade=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.5)
