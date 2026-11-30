import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema5_alert_breakdown_short import (
    Ema5AlertBreakdownShort,
    Ema5AlertBreakdownShortConfig,
)
from strategies.ema5_alert_breakdown_short import strategy as strategy_module


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Ema5AlertBreakdownShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema5AlertBreakdownShort(config)
        self.assertEqual(strategy.config.ema_length, 5)

    def test_advance_synthetic_bars(self):
        config = Ema5AlertBreakdownShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_length=3,
            warmup_days=10,
        )
        strategy = Ema5AlertBreakdownShort(config)
        bar_type = config.bar_type
        for i in range(20):
            price = 100.0 + i * 0.4
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 0.2:.2f}"),
                close=Price.from_str(f"{price + 0.5:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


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
        result = Ema5AlertBreakdownShort._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "ema5-alert-breakdown-short"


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
    return Ema5AlertBreakdownShortConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema5AlertBreakdownShort(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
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
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = Ema5AlertBreakdownShort


def test_risk_multiplier_preserves_source_quantity_and_is_capped(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    # Stop distance 4 at price 100: source qty = capital x 0.2% / 4 = 50 units.
    multiplier = strategy_module.risk_size_multiplier(
        risk_pct=cfg.risk_per_trade_pct, stop_distance=4.0, price=100.0,
        order_fraction=cfg.order_fraction)
    assert 0.0 < multiplier < 1.0
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        qty = CLS._qty(stub, 100.0, multiplier)
    # Contract multiplier 2 in the stub halves the contract count.
    assert qty == pytest.approx(cfg.initial_capital * 0.002 / 4.0 / 2.0, abs=0.01)
    event = _event(capsys)
    assert event["context"]["strategy_size_multiplier"] == pytest.approx(multiplier)
    tight = strategy_module.risk_size_multiplier(
        risk_pct=cfg.risk_per_trade_pct, stop_distance=0.01, price=100.0,
        order_fraction=cfg.order_fraction)
    assert tight == 1.0
    assert strategy_module.risk_size_multiplier(
        risk_pct=0.2, stop_distance=0.0, price=100.0, order_fraction=0.3) == 0.0


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, trigger=False, open_positions=None,
              stop=110.0, target=90.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, risk_per_trade_pct=0.2, order_fraction=0.3),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _stop_price=stop, _take_profit_price=target,
        _alert_active=True, _alert_low=100.0, _alert_high=104.0,
        _advance=lambda bar, trade: trigger,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price, multiplier: calls.append(("qty", price, multiplier)) or None,
    )
    for name in ("_bracket_exit", "_latch_exit", "_clear_bracket"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_alert_high_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(109.99, 95.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 95.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("kwargs", [
    {"short": True, "stop": 0.0},
    {"short": True, "open_positions": []},
    {"long": True},
])
def test_unprotected_or_unexpected_positions_are_closed(kwargs):
    stub, calls, _ = _bar_stub(**kwargs)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_no_entry_while_exiting_and_alert_consumed():
    stub, calls, _ = _bar_stub(short=True, trigger=True)
    CLS.on_bar(stub, _market_bar(111.0, 95.0, 100.0))
    assert not [c for c in calls if c[0] == "qty"] and stub._alert_active is False


def test_exit_latch_holds_until_flat_without_pending_then_enters():
    stub, calls, _ = _bar_stub(pending=True, trigger=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "qty"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    assert stub._exit_pending is False
    multiplier = strategy_module.risk_size_multiplier(
        risk_pct=0.2, stop_distance=4.0, price=99.5, order_fraction=0.3)
    assert calls[-1] == ("qty", 99.5, pytest.approx(multiplier))
    assert (stub._stop_price, stub._take_profit_price) == (104.0, 96.0)


def test_no_second_short_while_short():
    stub, calls, _ = _bar_stub(short=True, trigger=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"risk_per_trade_pct": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
