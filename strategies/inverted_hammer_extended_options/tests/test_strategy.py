from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.inverted_hammer_extended_options as package
from strategies.inverted_hammer_extended_options.strategy import (
    InvertedHammerExtendedOptions,
)
from strategies.inverted_hammer_extended_options.strategy import (
    InvertedHammerExtendedOptionsConfig,
)
from strategies.inverted_hammer_extended_options.strategy import inverted_hammer_signal
from strategies.inverted_hammer_extended_options.strategy import pine_ema
from strategies.inverted_hammer_extended_options import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
C = InvertedHammerExtendedOptions


class InvertedHammerExtendedOptionsTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self):
        config = InvertedHammerExtendedOptionsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.downtrend_ema_period, 10)
        self.assertEqual(config.upper_wick_min, 2.0)
        self.assertEqual(config.upper_wick_max, 20.0)
        self.assertEqual(config.lower_wick_max, 1.0)
        self.assertEqual(config.body_min_pct, 2.0)
        self.assertFalse(config.positive_candles_only)
        self.assertFalse(config.broke_previous_high)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertEqual(config.warmup_days, 3)

    def test_signal_preserves_inclusive_wicks_and_strict_body_threshold(self):
        signal = inverted_hammer_signal(
            open_price=90.0,
            high=112.0,
            low=89.0,
            close=100.0,
            previous_high=111.0,
            ema=101.0,
            downtrend_ema_period=10,
            upper_wick_min=1.2,
            upper_wick_max=1.2,
            lower_wick_max=0.1,
            body_min_pct=2.0,
            positive_candles_only=False,
            broke_previous_high=True,
        )

        self.assertEqual(signal.body, 10.0)
        self.assertEqual(signal.upper_wick, 12.0)
        self.assertEqual(signal.lower_wick, 1.0)
        self.assertTrue(signal.entry)

        boundary = inverted_hammer_signal(
            open_price=100.0,
            high=200.0,
            low=0.0,
            close=104.0,
            previous_high=None,
            ema=None,
            downtrend_ema_period=0,
            upper_wick_min=2.0,
            upper_wick_max=100.0,
            lower_wick_max=25.0,
            body_min_pct=2.0,
            positive_candles_only=False,
            broke_previous_high=False,
        )
        self.assertFalse(boundary.entry)

    def test_optional_checks_and_downtrend_direction(self):
        common = dict(
            open_price=100.0,
            high=122.0,
            low=99.0,
            close=110.0,
            previous_high=123.0,
            upper_wick_min=1.2,
            upper_wick_max=2.0,
            lower_wick_max=0.1,
            body_min_pct=2.0,
            positive_candles_only=True,
        )
        self.assertFalse(
            inverted_hammer_signal(
                **common,
                ema=109.0,
                downtrend_ema_period=10,
                broke_previous_high=False,
            ).entry,
        )
        self.assertFalse(
            inverted_hammer_signal(
                **common,
                ema=111.0,
                downtrend_ema_period=10,
                broke_previous_high=True,
            ).entry,
        )
        self.assertTrue(
            inverted_hammer_signal(
                **common,
                ema=None,
                downtrend_ema_period=0,
                broke_previous_high=False,
            ).entry,
        )

    def test_pine_ema_uses_first_close_seed_and_can_be_disabled(self):
        first = pine_ema(None, 100.0, 10)

        self.assertEqual(first, 100.0)
        self.assertAlmostEqual(pine_ema(first, 110.0, 10), 101.81818181818181)
        self.assertIsNone(pine_ema(100.0, 110.0, 0))

    def test_negative_ema_period_is_rejected(self):
        config = InvertedHammerExtendedOptionsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
            downtrend_ema_period=-1,
        )

        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            InvertedHammerExtendedOptions(config)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [InvertedHammerExtendedOptionsConfig])
        self.assertEqual(strategies, [InvertedHammerExtendedOptions])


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
        result = C._qty(stub, 100.0)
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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, entry=False,
              avg_px_open=100.0, open_positions=None, qty=1.5):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_signal=lambda bar: SimpleNamespace(entry=entry),
        _has_pending=lambda: pending,
        _qty=lambda price: (calls.append(("size", price)) or qty),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(C, name), stub))
    return stub, calls, state


def test_entry_goes_through_managed_sizing():
    stub, calls, _ = _bar_stub(entry=True)
    C.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY, 1.5)]


def test_no_entry_while_position_or_order_open_or_sizing_rejected():
    stub, calls, _ = _bar_stub(long=True, entry=True)
    C.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    stub2, calls2, _ = _bar_stub(entry=True, pending=True)
    C.on_bar(stub2, _market_bar(102.0, 98.0, 100.0))
    stub3, calls3, _ = _bar_stub(entry=True, qty=None)
    C.on_bar(stub3, _market_bar(102.0, 98.0, 100.0))
    assert calls == [] and calls2 == [] and calls3 == [("size", 100.0)]


def test_long_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    C.on_bar(stub, _market_bar(101.0, 90.1, 95.0))
    assert calls == []
    stub._update_signal = lambda bar: SimpleNamespace(entry=True)
    C.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=60.0)
    C.on_bar(stub, _market_bar(61.0, 54.1, 55.0))
    assert calls == []
    C.on_bar(stub, _market_bar(61.0, 54.0, 55.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_unrecorded_or_short_net_position_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(short=True)
    C.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, entry=True)
    stub._exit_pending = True
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending = lambda: False
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY, 1.5)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return InvertedHammerExtendedOptionsConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.02},
    {"order_fraction": 1.2, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        C(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = C(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 HYPE at the median HYPEUSDT daily close 61.133 (2026-05-22..2026-08-20).
    assert strategy.config.initial_capital * strategy.config.order_fraction == pytest.approx(61.133, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
