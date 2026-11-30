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

from strategies.orb_reversal_breakout_dual_tp_flip import (
    OrbReversalBreakoutDualTpFlip,
    OrbReversalBreakoutDualTpFlipConfig,
)
from strategies.orb_reversal_breakout_dual_tp_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = OrbReversalBreakoutDualTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=5,
            ema_slow_length=8,
            sma_mid_length=10,
            sma_trend_length=15,
            rsi_length=5,
            atr_length=5,
            stop_lookback=5,
            orb_bars=5,
        )
        self.strategy = OrbReversalBreakoutDualTpFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.orb_bars, 5)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        last = None
        for index in range(80):
            close += 200.0 if index % 2 else -120.0
            bar = _bar(
                self.bar_type,
                open_=close - 80.0,
                high=close + 400.0,
                low=close - 400.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False, volume=500.0)
        self.assertIsNotNone(last)


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = OrbReversalBreakoutDualTpFlip._qty(stub, 100.0)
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
    return OrbReversalBreakoutDualTpFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = OrbReversalBreakoutDualTpFlip(_config())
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



CLS = OrbReversalBreakoutDualTpFlip
BAR = BarType.from_str(f"{INSTRUMENT}-1-HOUR-LAST-EXTERNAL")


def _dbl(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_dbl(high), low=_dbl(low), close=_dbl(close),
                           volume=_dbl(10.0))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), qty=2.0,
              position_qty=2.0, stop=95.0, tp1=102.0, tp2=110.0, record=True):
    calls = []
    positions = [SimpleNamespace(quantity=position_qty, avg_px_open=100.0)] if record else []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, _bar_idx=0,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, target_1_pct=25.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if (long or short) else []),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["reduce_only"])),
        _exit_pending=False, _qty_total=qty, _vol_stop=stop, _tp1=tp1, _tp2=tp2,
        _breakeven=False, _tp1_hit=False,
        _advance=lambda bar, trade, volume: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_position=lambda side, close, high, low: calls.append(("open", side, close)),
    )
    for name in ("_manage_position", "_latch_exit", "_reset_levels", "_reduce"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def test_atr_stop_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._vol_stop == 0.0


def test_tp1_partial_is_reduce_only_from_actual_position():
    stub, calls = _bar_stub(short=True, stop=105.0, tp1=98.0, tp2=90.0)
    CLS.on_bar(stub, _market_bar(101.0, 98.0, 99.0))
    assert calls == [("submit", OrderSide.BUY, True)]
    assert stub._tp1_hit is True and stub._exit_pending is False


def test_restart_without_level_state_closes_through_latch():
    stub, calls = _bar_stub(long=True, qty=0.0, stop=0.0, tp1=0.0, tp2=0.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, record=False)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_no_entry_while_positioned_and_latch_releases_when_flat():
    stub, calls = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    flat, flat_calls = _bar_stub(pending=True, signals=(True, False))
    flat._exit_pending = True
    CLS.on_bar(flat, _market_bar(101.0, 99.0, 100.0))
    assert flat._exit_pending is True and flat_calls == [("cancel", INSTRUMENT)]
    flat._has_pending = lambda: False
    CLS.on_bar(flat, _market_bar(101.0, 99.0, 100.0))
    assert flat._exit_pending is False and flat_calls[-1] == ("open", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_atr_mult": 0.05},
    {"target_1_pct": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        OrbReversalBreakoutDualTpFlip(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
