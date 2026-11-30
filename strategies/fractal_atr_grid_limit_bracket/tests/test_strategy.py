import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fractal_atr_grid_limit_bracket import (
    FractalAtrGridLimitBracket,
    FractalAtrGridLimitBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = FractalAtrGridLimitBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FractalAtrGridLimitBracket(config)
        self.assertEqual(strategy.config.atr_length, 14)

    def test_advance_numeric_path(self) -> None:
        config = FractalAtrGridLimitBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_length=3,
            sma_length=5,
        )
        strategy = FractalAtrGridLimitBracket(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(30):
            close += 1.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 2.0:.2f}"),
                low=Price.from_str(f"{close - 2.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._atr.initialized)
        self.assertTrue(strategy._sma.initialized)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.fractal_atr_grid_limit_bracket import strategy as strategy_module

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
        result = FractalAtrGridLimitBracket._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "fractal-atr-grid-limit-bracket"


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


def _state(**overrides):
    base = {"atr": 5.0, "bullish": True, "bearish": False, "fractal_high": None,
            "fractal_low": 95.0, "grid_high": None, "grid_low": 92.5,
            "long_stop": 92.5, "short_stop": None}
    base.update(overrides)
    return base


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
              open_positions=None, state=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               volatility_threshold=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _tp_price=None, _sl_price=None,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_clear_brackets", "_refresh_long_brackets",
                 "_refresh_short_brackets", "_long_bracket_hit", "_short_bracket_hit"):
        setattr(stub, name, MethodType(getattr(FractalAtrGridLimitBracket, name), stub))
    return stub, calls, st


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_grid_touch_enters_once_through_sizing():
    stub, calls, _ = _bar_stub(state=_state())
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 92.0, 99.0))
    assert calls == [("enter", OrderSide.BUY, 99.0)]
    assert stub._sl_price == 92.5


def test_long_stop_loss_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, state=_state(fractal_low=None))
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_loss_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, state=_state(fractal_low=None))
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, st = _bar_stub(long=True, avg_px_open=100.0, state=_state())
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 80.0, 85.0))
    st.update(long=False, positions=[], pending=True)
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 92.0, 99.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    st["pending"] = False
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 92.0, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 99.0)


def test_restart_position_without_bracket_state_keeps_stop_from_average_entry():
    # Restart: no remembered brackets and no new fractal, only the cached average entry.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0,
                               state=_state(fractal_low=None, long_stop=None))
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [] and stub._sl_price is None
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 89.0, 91.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], state=_state())
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_checked_before_indicators_are_warm():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, state=None)
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 85.0, 88.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_open_position_or_pending_order_blocks_new_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, state=_state())
    FractalAtrGridLimitBracket.on_bar(stub, _market_bar(101.0, 92.0, 99.0))
    stub2, calls2, _ = _bar_stub(pending=True, state=_state())
    FractalAtrGridLimitBracket.on_bar(stub2, _market_bar(101.0, 92.0, 99.0))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FractalAtrGridLimitBracketConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        FractalAtrGridLimitBracket(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = FractalAtrGridLimitBracket(_config())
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
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert profile["shorting_required"] is True
