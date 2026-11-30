import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema9_21_rsi_pct_bracket_flip import Ema921RsiPctBracketFlip, Ema921RsiPctBracketFlipConfig
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema9_21_rsi_pct_bracket_flip import strategy as strategy_module


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema921RsiPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema921RsiPctBracketFlip(config)
        self.assertEqual(strategy.config.ema_fast_length, 9)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = Ema921RsiPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ema_fast_length=3,
            ema_slow_length=5,
            rsi_length=5,
            warmup_days=30,
        )
        strategy = Ema921RsiPctBracketFlip(config)
        bar_count = min(3000, config.warmup_days * 1)
        price = 50000.0
        for index in range(bar_count):
            price += 150.0 if index % 2 == 0 else -120.0
            long_sig, short_sig = strategy._advance(_bar(bar_type, price, index), trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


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
        result = Ema921RsiPctBracketFlip._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "ema9-21-rsi-pct-bracket-flip"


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
    return Ema921RsiPctBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"fill_stop_loss_pct": 0.05},
    {"fill_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.001},
    {"ema_fast_length": 21},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema921RsiPctBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema921RsiPctBracketFlip(_config())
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["fill_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, exit_long=False, exit_short=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, fill_stop_loss_pct=10.0,
                               stop_loss_pct=1.0, take_profit_pct=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=0.0, _take_profit_price=0.0,
        _exit_long=exit_long, _exit_short=exit_short,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_set_brackets", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(Ema921RsiPctBracketFlip, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), exit_short=True)
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    Ema921RsiPctBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False))
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    Ema921RsiPctBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False))
    Ema921RsiPctBracketFlip.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Ema921RsiPctBracketFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_fill_stop_cancels_and_closes_reduce_only_with_latch():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), avg_px_open=100.0)
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_fill_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    stub._stop_price, stub._take_profit_price = 1000.0, 1.0  # keep the source bracket inert
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(109.99, 99.5, 105.0))
    assert ("cancel", INSTRUMENT) not in calls
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(110.0, 99.5, 105.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_source_brackets_refresh_from_close_and_close_without_latch():
    stub, calls, _ = _bar_stub(long=True)
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(99.0) and stub._take_profit_price == pytest.approx(102.0)
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(102.5, 99.5, 102.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False
    assert stub._stop_price == 0.0


def test_opposite_cross_closes_without_entry():
    stub, calls, _ = _bar_stub(long=True, exit_long=True)
    stub._stop_price, stub._take_profit_price = 50.0, 500.0
    Ema921RsiPctBracketFlip.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_entry_sets_brackets_only_after_approved_sizing():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=1.0, take_profit_pct=2.0),
        _stop_price=0.0, _take_profit_price=0.0, _qty=lambda price: None,
        submit_order=submitted.append,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    stub._set_brackets = MethodType(Ema921RsiPctBracketFlip._set_brackets, stub)
    Ema921RsiPctBracketFlip._enter(stub, OrderSide.SELL, 100.0)
    assert submitted == [] and stub._stop_price == 0.0
    stub._qty = lambda price: 1.5
    Ema921RsiPctBracketFlip._enter(stub, OrderSide.SELL, 100.0)
    assert submitted[0]["order_side"] == OrderSide.SELL and submitted[0]["quantity"] == 1.5
    assert stub._stop_price == pytest.approx(101.0) and stub._take_profit_price == pytest.approx(98.0)


if __name__ == "__main__":
    unittest.main()
