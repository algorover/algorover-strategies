import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema9_21_swing_rr_bracket_flip import (
    Ema921SwingRrBracketFlip,
    Ema921SwingRrBracketFlipConfig,
)
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema9_21_swing_rr_bracket_flip import strategy as strategy_module

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, day: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += day * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Ema921SwingRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = Ema921SwingRrBracketFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 9)

    def test_advance_warmup_path(self):
        config = Ema921SwingRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_length=3,
            slow_ema_length=5,
            swing_lookback=3,
            warmup_days=10,
        )
        strategy = Ema921SwingRrBracketFlip(config)
        price = 1000.0
        for day in range(12):
            price += 5.0
            strategy._advance(_bar(price, day), trade=False)
        result = strategy._advance(_bar(price + 10.0, 12), trade=True)
        self.assertEqual(len(result), 4)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SIGNAL-INSTRUMENT"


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
        result = Ema921SwingRrBracketFlip._qty(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema9-21-swing-rr-bracket-flip"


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
    return Ema921SwingRrBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"fast_ema_length": 21},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema921SwingRrBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema921SwingRrBracketFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for other in variant["venues"].values():
            assert other["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["swing_lookback"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = Ema921SwingRrBracketFlip


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              swing=(95.0, 105.0), brackets=None):
    calls = []
    state = {"positions": [object()] if (long or short) else []}
    if brackets is None:
        brackets = (50.0, 500.0) if long else (500.0, 50.0) if short else (0.0, 0.0)
    advanced = []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, reward_risk_ratio=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=brackets[0], _take_profit_price=brackets[1],
        _advance=lambda bar, trade: advanced.append(trade) or (*signals, *swing),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, stop, tp: calls.append(("enter", side, price, stop, tp)),
    )
    stub.advanced = advanced
    for name in ("_latch_exit", "_is_flat", "_bracket_hit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_with_signal_bar_brackets_after_close():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 95.0, 115.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 95.0, 115.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert stub2._deferred_entry == (OrderSide.SELL, 100.0, 105.0, 85.0)
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_swing_stop_closes_reduce_only_and_keeps_brackets_for_retry():
    stub, calls, _ = _bar_stub(long=True, brackets=(95.0, 115.0))
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._stop_price == 95.0  # still armed: the close is retried next bar
    stub2, calls2, _ = _bar_stub(short=True, brackets=(105.0, 85.0))
    CLS.on_bar(stub2, _market_bar(104.99, 99.0, 100.0))
    assert calls2 == []
    CLS.on_bar(stub2, _market_bar(105.0, 99.0, 100.0))
    assert calls2 == [("close", INSTRUMENT, True)]


def test_bracket_exit_and_same_bar_signal_defers_reentry():
    stub, calls, _ = _bar_stub(long=True, brackets=(95.0, 115.0), signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 94.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 95.0, 115.0)


def test_unknown_brackets_latch_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, brackets=(0.0, 0.0), signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    state["positions"] = []
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0, 105.0, 85.0)


def test_pending_order_skips_trading_but_advances_indicators():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and stub.advanced == [False]


def test_entry_sets_brackets_only_after_approved_sizing():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        _stop_price=0.0, _take_profit_price=0.0, _qty=lambda price: None,
        submit_order=submitted.append,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    CLS._enter(stub, OrderSide.BUY, 100.0, 95.0, 115.0)
    assert submitted == [] and stub._stop_price == 0.0
    stub._qty = lambda price: 1.5
    CLS._enter(stub, OrderSide.BUY, 100.0, 95.0, 115.0)
    assert submitted[0]["quantity"] == 1.5
    assert (stub._stop_price, stub._take_profit_price) == (95.0, 115.0)


if __name__ == "__main__":
    unittest.main()
