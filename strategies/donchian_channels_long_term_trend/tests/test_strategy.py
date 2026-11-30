from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_channels_long_term_trend.strategy import DonchianChannelState
from strategies.donchian_channels_long_term_trend.strategy import DonchianChannelsLongTermTrendConfig


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = DonchianChannelsLongTermTrendConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            channel_length=20,
            middleband_mode="double",
        )
        self.assertEqual(config.channel_length, 20)
        self.assertEqual(config.middleband_mode, "double")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = DonchianChannelsLongTermTrendConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        middle_length = config.channel_length * (2 if config.middleband_mode == "double" else 1)
        self.assertGreaterEqual(config.warmup_days * 96, middle_length)


class DonchianChannelStateTest(unittest.TestCase):
    def test_double_mode_requires_two_channel_lengths(self) -> None:
        state = DonchianChannelState(2, "double")
        for value in (10.0, 20.0, 30.0, 40.0):
            self.assertIsNone(state.update(high=value, low=value - 5.0))
        levels = state.update(high=1000.0, low=-1000.0)
        assert levels is not None
        self.assertEqual(levels.upper, 40.0)
        self.assertEqual(levels.lower, 25.0)
        self.assertEqual(levels.middle, 22.5)

    def test_signal_bar_is_excluded_from_all_levels(self) -> None:
        state = DonchianChannelState(2, "regular")
        state.update(high=100.0, low=90.0)
        state.update(high=110.0, low=80.0)
        levels = state.update(high=1000.0, low=1.0)
        assert levels is not None
        self.assertEqual(levels.upper, 110.0)
        self.assertEqual(levels.lower, 80.0)
        self.assertEqual(levels.middle, 95.0)

    def test_regular_mode_uses_channel_length_for_midpoint(self) -> None:
        state = DonchianChannelState(2, "regular")
        state.update(high=100.0, low=90.0)
        state.update(high=120.0, low=80.0)
        levels = state.update(high=110.0, low=100.0)
        assert levels is not None
        self.assertEqual(levels.middle, 100.0)

    def test_invalid_middleband_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "middleband_mode"):
            DonchianChannelState(20, "unsupported")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.donchian_channels_long_term_trend import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DonchianChannelsLongTermTrend
V3_CONFIG = strategy_module.DonchianChannelsLongTermTrendConfig
SIZING = V3_CLASS._quantity
SLUG = "donchian-channels-long-term-trend"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.1}, {"leverage": 0.5}, {"middleband_mode": "bogus"}, {"order_fraction": 1.5, "max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide
from strategies.donchian_channels_long_term_trend.strategy import DonchianLevels

V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_LEVELS = DonchianLevels(upper=110.0, lower=90.0, middle=100.0)


def _bar_stub(*, long=False, short=False, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        channel=SimpleNamespace(update=lambda high, low: V3_LEVELS),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [1] if state["long"] or state["short"] else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: (kw["order_side"], kw["quantity"])),
        submit_order=lambda order: calls.append(("submit",) + order),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_reverse", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: close),
                           low=SimpleNamespace(as_double=lambda: close),
                           close=SimpleNamespace(as_double=lambda: close))


def _process(stub, close):
    V3_CLASS._process_bar(stub, _market_bar(close), allow_orders=True)


def test_v3_midpoint_exit_cancels_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True)
    _process(stub, 99.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    _process(stub, 111.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    _process(stub, 111.0)
    assert stub._exit_pending is False and calls[-2:] == [("size", 111.0), ("submit", OrderSide.BUY, 1.0)]


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True)
    _process(stub, 111.0)
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]  # still exposed
    state["short"] = False
    stub._deferred_entry = (OrderSide.BUY, 111.0)
    state["pending"] = True
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]  # pending order
    state["pending"] = False
    stub._deferred_entry = (OrderSide.BUY, 111.0)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("submit", OrderSide.BUY, 1.0)


def test_v3_flat_entry_waits_for_pending_orders():
    stub, calls, _ = _bar_stub(pending=True)
    _process(stub, 111.0)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
