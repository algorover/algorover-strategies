import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hull_ichimoku_donchian_macd_short_flip import (
    HullIchimokuDonchianMacdShortFlip,
    HullIchimokuDonchianMacdShortFlipConfig,
)
from strategies.hull_ichimoku_donchian_macd_short_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = HullIchimokuDonchianMacdShortFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            hull_period=5,
            conversion_periods=3,
            base_periods=5,
            lagging_span2_periods=6,
            macd_fast_length=3,
            macd_slow_length=5,
            macd_signal_length=2,
        )
        self.strategy = HullIchimokuDonchianMacdShortFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.decision_threshold, 0.001)

    def test_advance_numeric_path(self) -> None:
        close = 55000.0
        for index in range(80):
            close += 150.0 if index % 2 else -120.0
            bar = _bar(
                self.bar_type,
                high=close + 300.0,
                low=close - 300.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 60:
                self.assertIsNotNone(result)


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
        result = HullIchimokuDonchianMacdShortFlip._qty(stub, 100.0)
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
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hull-ichimoku-donchian-macd-short-flip"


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


SIGNAL = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
DAILY = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
LONG_STATE = (2.0, 1.0, 99.0, 100.0)


def _bar_stub(*, long=False, short=False, pending=False, state=LONG_STATE, entry=0.0,
              avg_px_open=100.0, open_positions=None, confidence=0.01):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions,
           "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL, daily_bar_type=DAILY, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, decision_threshold=0.001,
                               open_profit_stop_pct=0.0167, open_profit_target_pct=0.8333),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _entry_price=entry, _confidence=confidence,
        _ichimoku=SimpleNamespace(lead1=2.0, lead2=1.0),
        _macd=SimpleNamespace(macd=2.0, signal=1.0),
        _advance=lambda bar, trade: state,
        _has_pending=lambda: box["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_open_profit_pct", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(HullIchimokuDonchianMacdShortFlip, name), stub))
    return stub, calls, box


def _market_bar(close):
    return SimpleNamespace(bar_type=SIGNAL, close=SimpleNamespace(as_double=lambda: close))


EXIT = [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flat_consensus_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_open_position_never_adds_or_reverses():
    stub, calls, _ = _bar_stub(short=True, entry=100.0, state=LONG_STATE)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_open_profit_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, entry=100.0)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(98.4))
    assert calls == []
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(98.3))
    assert calls == EXIT
    assert stub._exit_pending is True and stub._entry_price == 0.0


def test_signal_close_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, entry=100.0, state=(100.0, 200.0, 101.0, 100.0),
                               confidence=-0.01)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert calls == EXIT and stub._exit_pending is True


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, entry=0.0, avg_px_open=100.0, state=None)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(101.0))
    assert calls == [] and stub._entry_price == 100.0
    stub2, calls2, _ = _bar_stub(short=True, entry=0.0, avg_px_open=100.0, state=None)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub2, _market_bar(101.7))
    assert calls2 == EXIT


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, entry=0.0, open_positions=[], state=None)
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert calls == EXIT and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, box = _bar_stub(pending=True)
    stub._exit_pending = True
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    box["pending"] = False
    HullIchimokuDonchianMacdShortFlip.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HullIchimokuDonchianMacdShortFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"open_profit_stop_pct": 1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HullIchimokuDonchianMacdShortFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HullIchimokuDonchianMacdShortFlip(_config())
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
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
