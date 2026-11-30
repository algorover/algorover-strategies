import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_fast_slow_trend_atr_cooldown_long import (
    EmaFastSlowTrendAtrCooldownLong,
    EmaFastSlowTrendAtrCooldownLongConfig,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = EmaFastSlowTrendAtrCooldownLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = EmaFastSlowTrendAtrCooldownLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trade_interval_bars, 72)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(70):
            close += 5.0
            bar = Bar(
                bar_type=self.bar_type,
                open=Price.from_str(f"{close - 2:.1f}"),
                high=Price.from_str(f"{close + 5:.1f}"),
                low=Price.from_str(f"{close - 5:.1f}"),
                close=Price.from_str(f"{close:.1f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = self.strategy._advance(bar, trade=False)
            self.assertFalse(result)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_fast_slow_trend_atr_cooldown_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
CLS = EmaFastSlowTrendAtrCooldownLong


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
        result = CLS._qty(stub, 100.0)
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
    return EmaFastSlowTrendAtrCooldownLongConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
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


def _bar_stub(*, long=False, pending=False, signal=False, avg_px_open=100.0,
              open_positions=None, stop=0.0, target=0.0, atr=2.0, atr_ready=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_atr_mult=1.2,
                               take_profit_atr_mult=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(initialized=atr_ready, value=atr),
        _exit_pending=False, _stop_price=stop, _take_profit_price=target,
        _bars_since_trade=0,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_bracket_hit", "_latch_exit", "_refresh_brackets", "_arm_brackets",
                 "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_hit_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signal=True, stop=97.6, target=104.0)
    CLS.on_bar(stub, _market_bar(101.0, 97.5, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_holding_refreshes_brackets_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, stop=97.0, target=105.0, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(97.6)
    assert stub._take_profit_price == pytest.approx(104.0)


def test_restart_without_recorded_brackets_rebuilds_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(97.6)
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub2, _market_bar(101.0, 97.5, 98.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_or_atr_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(long=True, atr_ready=False)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)
    assert stub._stop_price == pytest.approx(97.6) and stub._bars_since_trade == 0


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=True, stop=90.0, target=120.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub2, calls2, _ = _bar_stub(pending=True, signal=True)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_atr_mult": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
