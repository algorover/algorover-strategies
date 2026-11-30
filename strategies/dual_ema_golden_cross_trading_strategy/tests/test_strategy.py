import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_golden_cross_trading_strategy import (
    DualEmaGoldenCrossTradingStrategy,
    DualEmaGoldenCrossTradingStrategyConfig,
)
from strategies.dual_ema_golden_cross_trading_strategy import strategy as strategy_module
from strategies.dual_ema_golden_cross_trading_strategy.strategy import _SignalSnapshot

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
STRATEGY_CLS = DualEmaGoldenCrossTradingStrategy
SIZING = "_qty"


class DualEmaGoldenCrossTradingStrategyTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"
            ),
        }
        values.update(overrides)
        return DualEmaGoldenCrossTradingStrategyConfig(**values)

    def test_explicit_fmz_source_defaults(self):
        config = self._config()
        self.assertEqual(config.ema_short_length, 8)
        self.assertEqual(config.ema_long_length, 20)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_normalization_length, 20)
        self.assertEqual(config.bull_atr_threshold, 0.2)
        self.assertEqual(config.bear_atr_threshold, 0.5)
        self.assertEqual(config.adx_rma_length, 14)
        self.assertEqual(config.adx_high_level, 30.0)
        self.assertEqual(config.strength_ema_length, 50)
        self.assertEqual(config.strong_stop_loss_pct, 3.0)
        self.assertEqual(config.strong_take_profit_pct, 6.0)
        self.assertEqual(config.weak_stop_loss_pct, 4.0)
        self.assertEqual(config.weak_take_profit_pct, 8.0)
        self.assertEqual(config.volume_sma_length, 14)
        self.assertEqual(config.volume_multiplier, 1.5)
        self.assertEqual(config.supertrend_factor, 4.0)
        self.assertEqual(config.supertrend_atr_length, 14)
        self.assertEqual(config.minimum_holding_bars, 3)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"]
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualEmaGoldenCrossTradingStrategyConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])

    def test_marketplace_manifest_keeps_assigned_identity(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "dual-ema-golden-cross-trading-strategy")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(manifest["markets"]["timeframes"], ["5-minute"])

    def test_signal_helper_preserves_rma_of_close_exit_behavior(self):
        strategy = DualEmaGoldenCrossTradingStrategy(self._config())
        snapshots = []
        for index in range(60):
            close = 100.0 + index * 0.5
            snapshots.append(
                strategy._advance(
                    high=close + 1.0,
                    low=close - 1.0,
                    close=close,
                    volume=100.0,
                    trade=True,
                )
            )
        self.assertTrue(snapshots[-1].sell)
        self.assertFalse(snapshots[-1].volume_high)

    def test_dynamic_exit_regimes_remain_anchored_to_signal_price(self):
        strategy = DualEmaGoldenCrossTradingStrategy(self._config())
        self.assertEqual(
            strategy._risk_percents(close=101.0, strength_ema=100.0),
            (3.0, 6.0),
        )
        self.assertEqual(
            strategy._risk_percents(close=99.0, strength_ema=100.0),
            (4.0, 8.0),
        )
        strategy._set_brackets(entry=100.0, stop_loss_pct=3.0, take_profit_pct=6.0)
        self.assertEqual(strategy._stop_price, 97.0)
        self.assertEqual(strategy._take_profit_price, 106.0)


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _snapshot(buy=False, sell=False, volume_high=False):
    return _SignalSnapshot(buy=buy, sell=sell, volume_high=volume_high,
                           stop_loss_pct=3.0, take_profit_pct=6.0)


def _bar_stub(*, long=False, pending=False, snapshot=None, stop=0.0, take=0.0):
    calls = []
    state = {"long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, minimum_holding_bars=3),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        _exit_pending=False, _position_price=100.0 if stop else None,
        _bars_since_buy=0, _has_bought=bool(stop), _stop_price=stop, _take_profit_price=take,
        _advance=lambda **kw: snapshot or _snapshot(),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_bracket_hit", "_clear_position_state", "_set_brackets"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def test_flat_buy_signal_enters_with_managed_sizing_price():
    stub, calls, _ = _bar_stub(snapshot=_snapshot(buy=True))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    assert stub._stop_price == pytest.approx(97.0) and stub._take_profit_price == pytest.approx(106.0)


def test_buy_signal_does_not_add_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, snapshot=_snapshot(buy=True), stop=97.0, take=106.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, snapshot=_snapshot(buy=True))
    STRATEGY_CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_bracket_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, snapshot=_snapshot(buy=True), stop=97.0, take=106.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_bracket_boundaries_are_not_hit_inside_levels():
    stub, calls, _ = _bar_stub(long=True, stop=97.0, take=106.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(105.99, 97.01, 100.0))
    assert calls == []


def test_long_without_active_bracket_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, snapshot=_snapshot(buy=True), stop=97.0, take=106.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 96.0, 97.0))
    state["long"] = False
    stub._has_pending = lambda: True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_volume_gated_sell_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, snapshot=_snapshot(sell=True, volume_high=True),
                               stop=97.0, take=106.0)
    stub._bars_since_buy = 5
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._has_bought is False


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualEmaGoldenCrossTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"strong_stop_loss_pct": 0.05},
    {"weak_stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # One HYPE at the benchmark-window median daily close (61.133 USDT) over 100000 x 1.
    assert strategy.config.order_fraction == pytest.approx(61.133 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["strong_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["weak_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
