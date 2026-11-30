from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.present_trend.strategy import PresentTrend
from strategies.present_trend.strategy import PresentTrendConfig
from strategies.present_trend.strategy import PresentTrendState
from strategies.present_trend.strategy import position_action
from strategies.present_trend.strategy import select_price_source


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> PresentTrendConfig:
    """Build a compact valid configuration for focused unit tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "price_source": "hlc3",
        "length": 14,
        "multiplier": 1.618,
        "use_rsi": False,
        "trade_direction": "Both",
        "order_fraction": 0.1,
        "warmup_days": 2,
    }
    values.update(overrides)
    return PresentTrendConfig(**values)


class PresentTrendStateTests(unittest.TestCase):
    def test_source_defaults_construct_strategy_explicitly(self) -> None:
        strategy = PresentTrend(make_config())
        self.assertEqual(strategy.config.price_source, "hlc3")
        self.assertEqual(strategy.config.length, 14)
        self.assertEqual(strategy.config.multiplier, 1.618)
        self.assertFalse(strategy.config.use_rsi)
        self.assertEqual(strategy.config.trade_direction, "Both")
        self.assertEqual(strategy.config.order_fraction, 0.1)

    def test_mfi_uptrend_uses_atr_trailing_floor(self) -> None:
        state = PresentTrendState(length=2, multiplier=1.0, use_rsi=False)
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0, volume=10.0, rsi_source=10.0))
        self.assertIsNone(state.update(high=12.0, low=10.0, close=11.0, volume=10.0, rsi_source=11.0))
        self.assertEqual(state.value, 8.0)
        state.update(high=13.0, low=11.0, close=12.0, volume=10.0, rsi_source=12.0)
        self.assertEqual(state.value, 9.0)

    def test_barssince_confirmation_suppresses_unpaired_crosses(self) -> None:
        state = PresentTrendState(length=1, multiplier=1.0, use_rsi=False)
        state._bar_index = 10
        self.assertIsNone(state._confirmed_signal(buy_cross=True, sell_cross=False))
        state._bar_index = 12
        self.assertIsNone(state._confirmed_signal(buy_cross=False, sell_cross=True))
        state._bar_index = 14
        self.assertEqual(state._confirmed_signal(buy_cross=True, sell_cross=False), "BUY")
        state._bar_index = 16
        self.assertEqual(state._confirmed_signal(buy_cross=False, sell_cross=True), "SELL")

    def test_price_source_variants_match_pine_formulas(self) -> None:
        values = {"open_price": 8.0, "high": 12.0, "low": 6.0, "close": 10.0}
        self.assertEqual(select_price_source("hlc3", **values), 28.0 / 3.0)
        self.assertEqual(select_price_source("hl2", **values), 9.0)
        self.assertEqual(select_price_source("hlcc4", **values), 9.5)
        self.assertEqual(select_price_source("ohlc4", **values), 9.0)


class PositionLifecycleTests(unittest.TestCase):
    def test_both_direction_reverses_positions(self) -> None:
        self.assertEqual(position_action("BUY", "Both", is_long=False, is_short=False), "ENTER_LONG")
        self.assertEqual(position_action("SELL", "Both", is_long=True, is_short=False), "REVERSE_SHORT")
        self.assertEqual(position_action("BUY", "Both", is_long=False, is_short=True), "REVERSE_LONG")

    def test_one_sided_modes_close_on_opposite_trend(self) -> None:
        self.assertEqual(position_action("SELL", "Long", is_long=True, is_short=False), "CLOSE_LONG")
        self.assertIsNone(position_action("SELL", "Long", is_long=False, is_short=False))
        self.assertEqual(position_action("BUY", "Short", is_long=False, is_short=True), "CLOSE_SHORT")
        self.assertIsNone(position_action("BUY", "Short", is_long=False, is_short=False))


class RecommendedPresetTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = PresentTrendConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            }
        )
        PresentTrend(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402,F401
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402,F401
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.present_trend import strategy as strategy_module  # noqa: E402
from strategies.present_trend.strategy import PresentTrend as _V3Strategy  # noqa: E402
from strategies.present_trend.strategy import PresentTrendConfig as _V3Config  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"trade_direction": "Up"}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])
STOP = 5.0


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=STOP, trade_direction="Both"),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _signals=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


LOW_BREACH = 100.0 * (1 - STOP / 100.0)
HIGH_BREACH = 100.0 * (1 + STOP / 100.0)
LONG = (True, False)
SHORT = (False, True)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT_ID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.5)
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _V3Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    # A fresh instance holding a restored position has no local stop state: the stop is
    # derived from the cached avg_px_open, so it holds inside the band and exits past it.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT_ID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_long_only_mode_closes_without_opening_short():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    stub.config.trade_direction = "Long"
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT_ID, True)]
    assert stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
