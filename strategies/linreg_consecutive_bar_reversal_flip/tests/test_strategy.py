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

from strategies.linreg_consecutive_bar_reversal_flip import (
    LinregConsecutiveBarReversalFlip,
    LinregConsecutiveBarReversalFlipConfig,
)
from strategies.linreg_consecutive_bar_reversal_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")


class LinregConsecutiveBarReversalFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = LinregConsecutiveBarReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        self.strategy = LinregConsecutiveBarReversalFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.consecutive_bars_up, 1)
        self.assertEqual(self.config.slope_length, 14)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(25):
            close = 50000.0 + (i % 3 - 1) * 300.0
            open_px = close - 100.0 if i % 2 == 0 else close + 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{open_px:.2f}"),
                high=Price.from_str(f"{max(open_px, close) + 50:.2f}"),
                low=Price.from_str(f"{min(open_px, close) - 50:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 1_800_000_000_000,
                ts_init=ts + i * 1_800_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if i >= 14:
                self.assertIsNone(result)
        self.assertEqual(len(self.strategy._hlc3), 14)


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
        result = LinregConsecutiveBarReversalFlip._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "linreg-consecutive-bar-reversal-flip"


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


def test_last_pyramid_leg_fits_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = int(cfg.max_pyramid_legs)
    # Last allowed leg: (legs - 1) legs already filled.
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Filled legs plus one reserved leg: the next leg would exceed the envelope.
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


def _bar_stub(*, long=False, short=False, pending=False, signals=None,
              avg_px_open=100.0, open_positions=None, long_legs=0, short_legs=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, max_pyramid_legs=2),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _long_legs=long_legs, _short_legs=short_legs,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(LinregConsecutiveBarReversalFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


# signals = (close_long, enter_short, close_short, enter_long)
def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, long_legs=2, signals=(True, True, False, False))
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 101.0) and stub._long_legs == 0
    state["positions"] = []
    LinregConsecutiveBarReversalFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 101.0)
    assert stub._deferred_entry is None and stub._short_legs == 1


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(False, False, True, True))
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    LinregConsecutiveBarReversalFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(False, False, True, True))
    LinregConsecutiveBarReversalFlip.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    LinregConsecutiveBarReversalFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_pyramid_adds_until_source_leg_bound():
    stub, calls, _ = _bar_stub(short=True, short_legs=1, signals=(False, True, False, False))
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)] and stub._short_legs == 2
    stub2, calls2, _ = _bar_stub(short=True, short_legs=2, signals=(False, True, False, False))
    LinregConsecutiveBarReversalFlip.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [] and stub2._short_legs == 2


def test_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, long_legs=2, signals=(False, False, False, True), avg_px_open=100.0)
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and stub._long_legs == 0


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_leg_state_rebuilds_stop_from_average_entry():
    # After a restart legs/latch state is empty; the stop is recomputed from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, long_legs=0, avg_px_open=200.0)
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(201.0, 181.0, 185.0))
    assert calls == []
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(201.0, 180.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(False, False, False, True))
    stub._exit_pending = True
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    LinregConsecutiveBarReversalFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return LinregConsecutiveBarReversalFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.4},
    {"max_pyramid_legs": 3},
    {"max_total_exposure_fraction": 1.2, "order_fraction": 0.3},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        LinregConsecutiveBarReversalFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = LinregConsecutiveBarReversalFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.3)
    assert c.order_fraction * c.max_pyramid_legs <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}
