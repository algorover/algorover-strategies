from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.ema_macd_supertrend_adx_atr.strategy import EmaMacdSupertrendAdxAtrStrategy
from strategies.ema_macd_supertrend_adx_atr.strategy import EmaMacdSupertrendAdxAtrStrategyConfig
from strategies.ema_macd_supertrend_adx_atr.strategy import _PineEma
from strategies.ema_macd_supertrend_adx_atr.strategy import _PineRma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class EmaMacdSupertrendAdxAtrStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "ema_macd_supertrend_adx_atr", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, EmaMacdSupertrendAdxAtrStrategy)
        self.assertIs(descriptor.config_cls, EmaMacdSupertrendAdxAtrStrategyConfig)

    def test_default_config_preserves_source_numbers_and_daily_bar(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(EmaMacdSupertrendAdxAtrStrategyConfig, payload["strategy"])

        self.assertEqual(config.fast_ema_length, 12)
        self.assertEqual(config.slow_ema_length, 26)
        self.assertEqual(config.macd_signal_length, 9)
        self.assertEqual(config.adx_length, 14)
        self.assertEqual(config.adx_threshold, 15.0)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.volatility_atr_length, 20)
        self.assertEqual(config.volatility_ratio, 0.5)
        self.assertEqual(config.supertrend_atr_length, 10)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.order_fraction, 0.7)
        self.assertEqual(config.warmup_days, 60)
        self.assertTrue(str(config.bar_type).endswith("1-DAY-LAST-EXTERNAL"))

    def test_pine_ema_and_rma_use_sma_seeds(self) -> None:
        ema = _PineEma(3)
        rma = _PineRma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        self.assertIsNone(rma.update(1.0))
        self.assertIsNone(rma.update(2.0))
        self.assertEqual(rma.update(3.0), 2.0)
        self.assertEqual(rma.update(5.0), 3.0)

    def test_entry_direction_preserves_confirmed_ema_crossings(self) -> None:
        common = {
            "adx": 16.0,
            "adx_threshold": 15.0,
            "atr": 10.0,
            "volatility_atr": 12.0,
            "volatility_ratio": 0.5,
        }
        self.assertEqual(
            EmaMacdSupertrendAdxAtrStrategy._entry_side(
                fast=101.0,
                slow=100.0,
                previous_fast=99.0,
                previous_slow=100.0,
                histogram=1.0,
                **common,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            EmaMacdSupertrendAdxAtrStrategy._entry_side(
                fast=99.0,
                slow=100.0,
                previous_fast=101.0,
                previous_slow=100.0,
                histogram=-1.0,
                **common,
            ),
            OrderSide.SELL,
        )

    def test_entry_rejects_missing_confirmation(self) -> None:
        side = EmaMacdSupertrendAdxAtrStrategy._entry_side(
            fast=101.0,
            slow=100.0,
            previous_fast=99.0,
            previous_slow=100.0,
            histogram=-1.0,
            adx=16.0,
            adx_threshold=15.0,
            atr=10.0,
            volatility_atr=12.0,
            volatility_ratio=0.5,
        )

        self.assertIsNone(side)

    def test_supertrend_crosses_close_only_matching_position_side(self) -> None:
        self.assertEqual(
            EmaMacdSupertrendAdxAtrStrategy._exit_signals(
                close=95.0,
                supertrend=96.0,
                previous_close=101.0,
                previous_supertrend=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            EmaMacdSupertrendAdxAtrStrategy._exit_signals(
                close=105.0,
                supertrend=104.0,
                previous_close=99.0,
                previous_supertrend=100.0,
            ),
            (False, True),
        )

    def test_marketplace_declares_slug(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(marketplace["slug"], "ema-macd-supertrend-adx-atr")

    def test_package_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_macd_supertrend_adx_atr import strategy as strategy_module

Cls = EmaMacdSupertrendAdxAtrStrategy
SLUG = "ema-macd-supertrend-adx-atr"


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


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
        result = Cls._qty(stub, 100.0)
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
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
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
    return EmaMacdSupertrendAdxAtrStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.7},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.7)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert profile["shorting_required"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade=True: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


NO_SIGNAL = (None, False, False)


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=NO_SIGNAL)
    Cls.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, signals=(OrderSide.BUY, False, False))
    Cls.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_restart_position_without_stop_record_is_protected():
    # After a restart the stop is rebuilt from avg_px_open; without a strategy
    # position record the net position is closed through the exit latch.
    stub, calls, _ = _bar_stub(long=True, signals=NO_SIGNAL, avg_px_open=100.0)
    Cls.on_bar(stub, _market_bar(101.0, 89.0, 95.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(long=True, signals=NO_SIGNAL, open_positions=[])
    Cls.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(OrderSide.BUY, False, False))
    stub._exit_pending = True
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(OrderSide.BUY, False, False))
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._has_pending = lambda: False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_flat_entry_same_side_hold_pending_guard_and_supertrend_exit():
    stub, calls, _ = _bar_stub(signals=(OrderSide.SELL, False, False))
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, signals=(OrderSide.BUY, False, False))
    Cls.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(signals=(OrderSide.BUY, False, False), pending=True)
    Cls.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls3 == []
    stub4, calls4, _ = _bar_stub(long=True, signals=(None, True, False))
    Cls.on_bar(stub4, _market_bar(101.0, 99.0, 100.0))
    assert calls4 == [("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
