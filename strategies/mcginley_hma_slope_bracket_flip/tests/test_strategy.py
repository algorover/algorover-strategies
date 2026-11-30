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

from strategies.mcginley_hma_slope_bracket_flip import (
    McginleyHmaSlopeBracketFlip,
    McginleyHmaSlopeBracketFlipConfig,
)
from strategies.mcginley_hma_slope_bracket_flip import strategy as strategy_module


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    open_ = min(max(close, low), high)
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = McginleyHmaSlopeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.mcg_length, 50)
        self.assertEqual(config.hma_length, 50)
        self.assertEqual(config.stop_loss_pct, 5.0)

    def test_advance_warms_indicator_path(self) -> None:
        strategy = McginleyHmaSlopeBracketFlip(
            McginleyHmaSlopeBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                mcg_length=5,
                hma_length=5,
            )
        )
        signals = None
        for i in range(30):
            base = 100.0 + i * 0.5
            high = base + 1.5
            low = base - 1.0
            close = base + (0.4 if i % 2 == 0 else -0.2)
            signals = strategy._advance(_bar(high, low, close, i + 1), trade=True)
        if signals is not None:
            self.assertIn("enter_long", signals)
            self.assertIn("close_short", signals)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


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
        result = McginleyHmaSlopeBracketFlip._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "mcginley-hma-slope-bracket-flip"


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


def _bar_stub(*, long=False, short=False, pending=False, signals=None, stop=0.0, tp=0.0,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _is_long=long, _is_short=short,
        _stop_price=stop, _take_profit_price=tp,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    sig = {"enter_long": False, "enter_short": False, "close_long": False, "close_short": False}
    sig.update(signals or {})
    stub._advance = lambda bar, trade: calls.append(("advance",)) or sig
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_rebuild_bracket", "_arm_bracket",
                 "_clear_state"):
        setattr(stub, name, MethodType(getattr(McginleyHmaSlopeBracketFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _orders(calls):
    return [c for c in calls if c[0] != "advance"]


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals={"enter_short": True})
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_enter_arms_bracket_only_after_submission():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, risk_reward_ratio=2.0),
        _qty=lambda price: None, _is_long=False, _is_short=False,
        _stop_price=0.0, _take_profit_price=0.0,
        submit_order=submitted.append, order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    stub._arm_bracket = MethodType(McginleyHmaSlopeBracketFlip._arm_bracket, stub)
    McginleyHmaSlopeBracketFlip._enter(stub, OrderSide.BUY, 100.0)
    assert submitted == [] and stub._stop_price == 0.0
    stub._qty = lambda price: 1.5
    McginleyHmaSlopeBracketFlip._enter(stub, OrderSide.BUY, 100.0)
    assert len(submitted) == 1 and stub._is_long
    assert stub._stop_price == pytest.approx(95.0) and stub._take_profit_price == pytest.approx(110.0)


def test_no_entry_while_position_open_even_after_slope_exit():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, tp=110.0,
                               signals={"close_long": True, "enter_short": True})
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]


def test_stop_hit_cancels_closes_and_latches():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, tp=110.0, signals={"enter_long": True})
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert ("advance",) in calls
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_short_take_profit_and_stop_levels():
    stub, calls, _ = _bar_stub(short=True, stop=105.0, tp=90.0)
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(104.9, 90.1, 100.0))
    assert _orders(calls) == []
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(201.0, 199.0, 200.0))
    assert _orders(calls) == []
    assert stub._stop_price == pytest.approx(190.0) and stub._take_profit_price == pytest.approx(220.0)
    assert stub._is_long is True
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(201.0, 190.0, 191.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals={"enter_long": True})
    stub._exit_pending = True
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    McginleyHmaSlopeBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return McginleyHmaSlopeBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 60.0, "risk_reward_ratio": 2.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        McginleyHmaSlopeBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = McginleyHmaSlopeBracketFlip(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert profile["shorting_required"] is True



if __name__ == "__main__":
    unittest.main()
