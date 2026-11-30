import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_ema_hybrid_atr_bracket_flip import (
    KeltnerEmaHybridAtrBracketFlip,
    KeltnerEmaHybridAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 120:.2f}"),
        low=Price.from_str(f"{close - 120:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KeltnerEmaHybridAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KeltnerEmaHybridAtrBracketFlip(config)
        self.assertEqual(strategy.config.kc_length, 20)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = KeltnerEmaHybridAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            kc_length=10,
            fast_ema_length=5,
            slow_ema_length=8,
            trend_ema_length=12,
            warmup_days=5,
        )
        strategy = KeltnerEmaHybridAtrBracketFlip(config)
        price = 3000.0
        for index in range(60):
            price += 25.0 if index % 2 == 0 else -18.0
            strategy._advance(_bar(bar_type, price, index), trade=False)
        result = strategy._advance(_bar(bar_type, price, 60), trade=True)
        self.assertIsNotNone(result)



import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.keltner_ema_hybrid_atr_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KeltnerEmaHybridAtrBracketFlip
CONFIG_CLS = strategy_module.KeltnerEmaHybridAtrBracketFlipConfig
SIZE_METHOD = "_qty"
SLUG = "keltner-ema-hybrid-atr-bracket-flip"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds







# --- Stop / bracket / flip behaviour (stubbed engine) ---------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_bracket_hit", "_latch_exit", "_is_flat", "_stage", "_open_leg",
         "_set_brackets", "_clear_brackets", "_clear_legs"]
NO_SIGNAL = {"long_kc": False, "short_kc": False, "exit_long_kc": False, "exit_short_kc": False,
             "long_trend": False, "short_trend": False, "exit_long_trend": False,
             "exit_short_trend": False, "atr": 1.0}


def _sig(**kw):
    return {**NO_SIGNAL, **kw}


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0, atr_multiplier=1.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=0.0, _take_profit_price=0.0,
        _long_kc_active=long, _long_trend_active=False,
        _short_kc_active=short, _short_trend_active=False,
        _advance=lambda *a, **k: NO_SIGNAL if signals is None else signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_stop_from_actual_average_entry_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=_sig(short_kc=True))
    Strategy.on_bar(stub, _market_bar(100.0, 92.01, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _bar_stub(long=True, signals=_sig(short_kc=True))
    Strategy.on_bar(stub, _market_bar(100.0, 92.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_short_stop_from_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True)
    Strategy.on_bar(stub, _market_bar(107.99, 100.0, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    Strategy.on_bar(stub, _market_bar(108.0, 100.0, 100.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_close_anchored_bracket_refreshes_and_exits_through_latch():
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(100.0, 99.0, 100.0))
    assert stub._stop_price == pytest.approx(98.5) and stub._take_profit_price == pytest.approx(103.0)
    Strategy.on_bar(stub, _market_bar(100.0, 98.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=_sig(long_trend=True))
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 1.0, False, True)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._long_trend_active is True and stub._stop_price == pytest.approx(98.5)


def test_leg_exit_with_opposite_signal_defers_entry():
    stub, calls, _ = _bar_stub(long=True, signals=_sig(exit_long_kc=True, short_trend=True))
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert not _entries(calls) and stub._deferred_entry[0] == OrderSide.SELL


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=_sig(short_kc=True))
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True, signals=_sig(short_kc=True))
    Strategy.on_bar(stub2, _market_bar(100.0, 100.0, 100.0))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_restart_rebuilds_stop_from_average_entry():
    # No in-memory bracket or leg state after restart: the stop comes from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(200.0, 184.0, 190.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=_sig(long_kc=True))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=_sig(long_trend=True))
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert not calls and stub._long_trend_active is True


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signals=_sig(short_kc=True))
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)] and stub._short_kc_active is True


if __name__ == "__main__":
    unittest.main()
