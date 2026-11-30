from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import midas_mk_ii_ultimate_crypto_swing as strategy_package
from strategies.midas_mk_ii_ultimate_crypto_swing.strategy import MidasMkIiUltimateCryptoSwingConfig
from strategies.midas_mk_ii_ultimate_crypto_swing.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_accepts_nonnegative_histogram(self) -> None:
        self.assertEqual(fmz_signal(99.0, 100.0, 101.0, 100.0, 0.0, -2.0, -1.0), "LONG")

    def test_long_accepts_three_bar_histogram_rise(self) -> None:
        self.assertEqual(fmz_signal(99.0, 100.0, 101.0, 100.0, -1.0, -2.0, -3.0), "LONG")
        self.assertIsNone(fmz_signal(99.0, 100.0, 101.0, 100.0, -2.0, -1.0, -3.0))

    def test_short_accepts_nonpositive_histogram(self) -> None:
        self.assertEqual(fmz_signal(101.0, 100.0, 99.0, 100.0, 0.0, 2.0, 1.0), "SHORT")

    def test_short_accepts_three_bar_histogram_fall(self) -> None:
        self.assertEqual(fmz_signal(101.0, 100.0, 99.0, 100.0, 1.0, 2.0, 3.0), "SHORT")
        self.assertIsNone(fmz_signal(101.0, 100.0, 99.0, 100.0, 2.0, 1.0, 3.0))

    def test_signal_requires_a_cross(self) -> None:
        self.assertIsNone(fmz_signal(101.0, 100.0, 102.0, 100.0, 1.0, 0.0, -1.0))
        self.assertIsNone(fmz_signal(99.0, 100.0, 98.0, 100.0, -1.0, 0.0, 1.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MidasMkIiUltimateCryptoSwingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            ema_length=21,
            sma_length=55,
            macd_fast_length=55,
            macd_slow_length=89,
            macd_signal_length=9,
            warmup_days=2,
        )
        self.assertEqual((config.ema_length, config.sma_length), (21, 55))
        self.assertEqual(
            (config.macd_fast_length, config.macd_slow_length, config.macd_signal_length),
            (55, 89, 9),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MidasMkIiUltimateCryptoSwingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        required_bars = config.macd_slow_length + config.macd_signal_length + 1
        self.assertGreaterEqual(config.warmup_days * 96, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "midas_mk_ii_ultimate_crypto_swing",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MidasMkIiUltimateCryptoSwing")
        self.assertEqual(descriptor.config_cls.__name__, "MidasMkIiUltimateCryptoSwingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MidasMkIiUltimateCryptoSwing", "MidasMkIiUltimateCryptoSwingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "midas-mk-ii-ultimate-crypto-swing")
        self.assertTrue(payload["version"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.midas_mk_ii_ultimate_crypto_swing import strategy as strategy_module
from strategies.midas_mk_ii_ultimate_crypto_swing.strategy import MidasMkIiUltimateCryptoSwing

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
STRATEGY_CLS = MidasMkIiUltimateCryptoSwing
SIZING = "_qty"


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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, direction=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    book = {"positions": positions if open_positions is None else open_positions,
            "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"],
                                  is_net_short=lambda i: book["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: book["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda direction, price: calls.append(("enter", direction, price)),
    )

    def _process(bar, *, trade):
        calls.append(("process", trade))
        if trade and direction is not None and not book["pending"]:
            position = stub._position()
            if direction != position:
                stub._reverse_or_enter(direction, bar.close.as_double(), position)

    stub._process_bar = _process
    for name in ("_stop_hit", "_latch_exit", "_position", "_reverse_or_enter"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_opens_directly():
    stub, calls, _ = _bar_stub(direction="LONG")
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("process", True), ("enter", "LONG", 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, book = _bar_stub(short=True, direction="LONG")
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("process", True), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("LONG", 100.0)
    book["positions"], book["short"] = [], False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "LONG", 100.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(short=True, direction="LONG")
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, book2 = _bar_stub(short=True, direction="LONG")
    STRATEGY_CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    book2["positions"], book2["short"], book2["pending"] = [], False, True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, direction="SHORT", avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("process", False)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_stop_boundaries_use_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("process", True)]
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == [("process", True)]
    STRATEGY_CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls[1:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("process", False)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, book = _bar_stub(pending=True, direction="LONG")
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    book["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MidasMkIiUltimateCryptoSwingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.02},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
