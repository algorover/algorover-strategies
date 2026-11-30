import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_ema_atr_vol_filter_bracket_flip import (
    DualEmaAtrVolFilterBracketFlip,
    DualEmaAtrVolFilterBracketFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = DualEmaAtrVolFilterBracketFlipConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=5,
            ema_slow_length=8,
            atr_length=5,
            atr_mean_length=10,
            atr_std_length=10,
        )
        self.strategy = DualEmaAtrVolFilterBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_atr_mult, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 150.0
        for index in range(30):
            close += 1.5 if index % 2 else -1.0
            bar = _bar(
                self.bar_type,
                high=close + 3.0,
                low=close - 3.0,
                close=close,
                ts=index,
            )
            self.strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_ema_atr_vol_filter_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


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
        result = DualEmaAtrVolFilterBracketFlip._qty(stub, 100.0)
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
    assert two == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-ema-atr-vol-filter-bracket-flip"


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


def _bar_stub(*, long=False, short=False, pending=False, signal=(False, False),
              open_positions=None, prev_close=100.0, prev_atr=1.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "signal": signal}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        _prev_close=prev_close, _prev_atr=prev_atr,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR,
                               stop_atr_mult=2.0, take_profit_atr_mult=4.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: state["signal"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_flip_or_enter", "_has_strategy_position"):
        setattr(stub, name, MethodType(getattr(DualEmaAtrVolFilterBracketFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_crossover_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=(True, False))
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    DualEmaAtrVolFilterBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    DualEmaAtrVolFilterBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=(True, False))
    DualEmaAtrVolFilterBracketFlip.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    DualEmaAtrVolFilterBracketFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_bracket_stop_boundary_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True)
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.0, 98.01, 99.0))
    assert calls == []
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.0, 98.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_bracket_stop_boundary_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(short=True)
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.99, 99.0, 101.0))
    assert calls == []
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(102.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    DualEmaAtrVolFilterBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualEmaAtrVolFilterBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualEmaAtrVolFilterBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualEmaAtrVolFilterBracketFlip(_config())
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


if __name__ == "__main__":
    unittest.main()
