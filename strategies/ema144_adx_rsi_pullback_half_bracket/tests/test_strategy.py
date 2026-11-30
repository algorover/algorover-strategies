import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema144_adx_rsi_pullback_half_bracket import (
    Ema144AdxRsiPullbackHalfBracket,
    Ema144AdxRsiPullbackHalfBracketConfig,
)
from strategies.ema144_adx_rsi_pullback_half_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema144AdxRsiPullbackHalfBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Ema144AdxRsiPullbackHalfBracket(config)
        self.assertEqual(strategy.config.adx_threshold, 30.0)

    def test_advance_numeric_path(self) -> None:
        config = Ema144AdxRsiPullbackHalfBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast=5,
            ema_slow=8,
            adx_length=3,
            rsi_length=5,
            atr_length=3,
            rolling_length=5,
            warmup_days=30,
        )
        strategy = Ema144AdxRsiPullbackHalfBracket(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(30):
            close += 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.4f}"),
                high=Price.from_str(f"{close + 0.5:.4f}"),
                low=Price.from_str(f"{close - 0.5:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 20:
                self.assertIsNotNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = Ema144AdxRsiPullbackHalfBracket._qty(stub, 100.0)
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
    assert event["strategy_slug"] == _manifest()["slug"]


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
    return Ema144AdxRsiPullbackHalfBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema144AdxRsiPullbackHalfBracket(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, quantity=1.0, prev_close=None,
              prev_atr=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity, is_long=long)] \
        if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, rolling_length=3,
                               half_tp_pct=50.0, atr_stop_mult=1.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _half_taken=False, _highs=[100.0, 100.0], _lows=[99.0, 99.0],
        _prev_close=prev_close, _prev_atr=prev_atr,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_manage_exits", "_partial_close"):
        setattr(stub, name, MethodType(getattr(Ema144AdxRsiPullbackHalfBracket, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(99.5, 95.1, 96.0))
    assert calls == []
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(99.5, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True)
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(104.9, 99.5, 104.0))
    assert calls == []
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(105.0, 99.5, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_atr_stop_now_latches_reduce_only_exit():
    stub, calls, _ = _bar_stub(long=True, prev_close=100.0, prev_atr=1.0)
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(99.8, 98.4, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._half_taken is False


def test_half_take_profit_is_reduce_only_fraction_of_actual_position():
    stub, calls, _ = _bar_stub(long=True, quantity=0.8)
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(101.0, 99.5, 100.5))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1 and submits[0]["reduce_only"] is True
    assert submits[0]["order_side"] == OrderSide.SELL
    assert submits[0]["quantity"] == pytest.approx(0.4)
    assert stub._half_taken is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(99.5, 99.0, 99.2))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_no_entry_while_position_open():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False))
    Ema144AdxRsiPullbackHalfBracket.on_bar(stub, _market_bar(99.5, 99.0, 99.2))
    assert not [c for c in calls if c[0] == "enter"]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"ema_fast": 200},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema144AdxRsiPullbackHalfBracket(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
