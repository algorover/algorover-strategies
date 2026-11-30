import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_stack_rsi_stoch_atr_risk_flip import (
    EmaStackRsiStochAtrRiskFlip,
    EmaStackRsiStochAtrRiskFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 15:.2f}"),
        low=Price.from_str(f"{close - 15:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaStackRsiStochAtrRiskFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(EmaStackRsiStochAtrRiskFlip(config).config.risk_per_trade, 0.01)

    def test_advance_smoke(self) -> None:
        strategy = EmaStackRsiStochAtrRiskFlip(
            EmaStackRsiStochAtrRiskFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(80):
            strategy._advance(_bar(50000.0 + i * 20, i), trade=False)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_stack_rsi_stoch_atr_risk_flip import strategy as strategy_module
from strategies.ema_stack_rsi_stoch_atr_risk_flip.strategy import EmaStackRsiStochAtrRiskFlip, EmaStackRsiStochAtrRiskFlipConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-stack-rsi-stoch-atr-risk-flip"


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
        result = EmaStackRsiStochAtrRiskFlip._qty(stub, 100.0)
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
    return EmaStackRsiStochAtrRiskFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaStackRsiStochAtrRiskFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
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
    for name in ("stop_atr_mult", "risk_per_trade"):
        assert definitions[name]["constraints"]["minimum"] > 0


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
NO_SIGNAL = {"long_entry": False, "short_entry": False, "exit_long": False, "exit_short": False}


def _bar_stub(*, long=False, short=False, pending=False, state=None, avg_px_open=100.0,
              open_positions=None, atr=2.0, bracket=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_mult=2.0, take_profit_atr_mult=4.0,
                               trail_atr_mult=1.5, risk_per_trade=0.01, leverage=1.0,
                               order_fraction=0.3),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False,
        _atr=SimpleNamespace(initialized=atr is not None, value=atr),
        _stop_price=bracket[0] if bracket else 0.0,
        _take_profit_price=bracket[1] if bracket else 0.0,
        _peak_price=avg_px_open, _trough_price=avg_px_open, _trail_active=False,
        _trail_offset=0.0 if bracket is None else 3.0,
        _advance=lambda bar, trade: NO_SIGNAL if state is None else state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_bracket_ready", "_rebuild_brackets",
                 "_set_entry_brackets", "_reset_trade_state", "_manage_long_brackets",
                 "_manage_short_brackets", "_risk_size_multiplier"):
        setattr(stub, name, MethodType(getattr(EmaStackRsiStochAtrRiskFlip, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_risk_multiplier_is_bounded_by_managed_budget():
    stub, _, _ = _bar_stub(atr=1.0)
    assert stub._risk_size_multiplier(100.0) == 1.0
    stub2, _, _ = _bar_stub(atr=5.0)
    assert stub2._risk_size_multiplier(100.0) == pytest.approx(0.1 / 0.3)
    stub3, _, _ = _bar_stub(atr=None)
    assert stub3._risk_size_multiplier(100.0) is None


def test_bounded_multiplier_scales_managed_quantity(capsys):
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        qty = EmaStackRsiStochAtrRiskFlip._qty(stub, 100.0, strategy_size_multiplier=0.5)
    assert float(qty) == pytest.approx(100000.0 * 0.3 * 0.5 / 200.0, abs=0.01)
    assert _event(capsys)["context"]["strategy_size_multiplier"] == 0.5


def test_entry_sets_atr_brackets_only_when_flat():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, _ = _bar_stub(state={**NO_SIGNAL, "short_entry": True})
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (104.0, 92.0)


def test_stop_breach_latches_and_never_reenters_same_bar():
    stub, calls, _ = _bar_stub(long=True, bracket=(96.0, 108.0),
                               state={**NO_SIGNAL, "short_entry": True})
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(100.0, 95.9, 96.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not stub._bracket_ready()


def test_signal_exit_goes_through_latch():
    stub, calls, _ = _bar_stub(short=True, bracket=(104.0, 92.0),
                               state={**NO_SIGNAL, "exit_short": True})
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_rebuilds_brackets_from_average_entry_and_atr():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, atr=2.0)
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(200.0, 197.5, 199.0))
    # Rebuilt: stop 196, take-profit 208, trail 1.5 x ATR below the peak (200 -> 197).
    assert calls == [] and stub._take_profit_price == 208.0 and stub._stop_price == 197.0
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(199.0, 197.0, 197.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_record_or_atr_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, _ = _bar_stub(pending=True, state={**NO_SIGNAL, "long_entry": True})
    stub._exit_pending = True
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    EmaStackRsiStochAtrRiskFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_atr_mult": 0.05},
    {"risk_per_trade": 1.5},
    {"ema8_length": 20},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaStackRsiStochAtrRiskFlip(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
