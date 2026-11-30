import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide

from strategies.ema50_200_adx_rsi_atr_bracket_flip import strategy as strategy_module
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema50_200_adx_rsi_atr_bracket_flip import (
    Ema50200AdxRsiAtrBracketFlip,
    Ema50200AdxRsiAtrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 2:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema50200AdxRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(Ema50200AdxRsiAtrBracketFlip(config).config.adx_threshold, 20.0)

    def test_advance_smoke(self) -> None:
        strategy = Ema50200AdxRsiAtrBracketFlip(
            Ema50200AdxRsiAtrBracketFlipConfig(
                instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(220):
            strategy._advance(_bar(150.0 + i * 0.5, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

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
        result = Ema50200AdxRsiAtrBracketFlip._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema50-200-adx-rsi-atr-bracket-flip"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return Ema50200AdxRsiAtrBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'ema_fast_length': 200}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema50200AdxRsiAtrBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema50200AdxRsiAtrBracketFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_name in ():
        assert definitions[stop_name]["constraints"]["minimum"] > 0
    assert {c["kind"] for c in manifest["risk_controls"]} >= {"position_control", "risk_exit"}


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = Ema50200AdxRsiAtrBracketFlip


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), stop=0.0, take=0.0,
              submitted=True):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_mult=2.0, take_profit_atr_mult=4.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(initialized=True, value=1.0),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=take,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or submitted,
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_bracket_levels", "_bracket_hit",
                 "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entry_records_atr_bracket_only_when_submitted():
    stub, calls, _ = _bar_stub(signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (97.0, 104.0)
    rejected, _, _ = _bar_stub(signals=(True, False), submitted=False)
    CLS.on_bar(rejected, _market_bar(101.0, 99.0, 100.0))
    assert rejected._stop_price == 0.0


def test_flip_closes_first_and_opens_with_bracket_after_position_closed():
    stub, calls, state = _bar_stub(long=True, stop=90.0, take=120.0, signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0, (103.0, 96.0))
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert (stub._stop_price, stub._take_profit_price) == (103.0, 96.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, stop=90.0, take=120.0, signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, stop=90.0, take=120.0, signals=(False, True))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_short_stop_breach_cancels_closes_and_latches():
    stub, calls, _ = _bar_stub(short=True, stop=103.0, take=96.0)
    CLS.on_bar(stub, _market_bar(102.9, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(103.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_position_without_recorded_stop_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
