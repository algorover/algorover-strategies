import json
from pathlib import Path
import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_vwap_cbc_reversal import EmaVwapCbcReversal
from strategies.ema_vwap_cbc_reversal import EmaVwapCbcReversalConfig


class EmaVwapCbcReversalTests(unittest.TestCase):
    def setUp(self):
        self.config = EmaVwapCbcReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = EmaVwapCbcReversal(self.config)

    @staticmethod
    def _timestamp(hour: int) -> int:
        value = datetime(2026, 1, 1, hour % 24, tzinfo=timezone.utc)
        return int(value.timestamp() * 1_000_000_000) + (hour // 24) * 86_400_000_000_000

    def _advance(self, hour: int, close: float, high: float, low: float):
        return self.strategy._advance_values(
            ts_event=self._timestamp(hour),
            close=close,
            high=high,
            low=low,
            volume=10.0,
        )

    def test_config_preserves_source_defaults(self):
        self.assertEqual(self.config.fast_ema_period, 9)
        self.assertEqual(self.config.middle_ema_period, 20)
        self.assertEqual(self.config.slow_ema_period, 200)
        self.assertEqual(self.config.order_fraction, 1.0)

    def test_bullish_cbc_flip_enters_only_with_ema_and_vwap_alignment(self):
        for hour in range(20):
            self._advance(hour, 100.0, 100.5, 99.5)

        long_condition, short_condition, cbc_long, cbc_short = self._advance(
            20,
            110.0,
            110.5,
            109.5,
        )

        self.assertTrue(cbc_long)
        self.assertFalse(cbc_short)
        self.assertTrue(long_condition)
        self.assertFalse(short_condition)

    def test_reverse_cbc_flip_is_exposed_even_without_short_entry_filter(self):
        for hour in range(20):
            self._advance(hour, 100.0, 100.5, 99.5)
        self._advance(20, 110.0, 110.5, 109.5)

        long_condition, short_condition, cbc_long, cbc_short = self._advance(
            21,
            109.0,
            109.5,
            108.5,
        )

        self.assertFalse(cbc_long)
        self.assertTrue(cbc_short)
        self.assertFalse(long_condition)
        self.assertFalse(short_condition)

    def test_bearish_cbc_flip_enters_only_with_ema_and_vwap_alignment(self):
        for hour in range(20):
            self._advance(hour, 100.0, 100.5, 99.5)
        self._advance(20, 110.0, 110.5, 109.5)

        long_condition, short_condition, cbc_long, cbc_short = self._advance(
            21,
            90.0,
            90.5,
            89.5,
        )

        self.assertFalse(cbc_long)
        self.assertTrue(cbc_short)
        self.assertFalse(long_condition)
        self.assertTrue(short_condition)

    def test_cbc_requires_a_strict_previous_bar_break(self):
        self._advance(0, 100.0, 101.0, 99.0)

        _, _, cbc_long, cbc_short = self._advance(1, 101.0, 102.0, 100.0)

        self.assertFalse(cbc_long)
        self.assertFalse(cbc_short)
        self.assertFalse(self.strategy._cbc)

    def test_vwap_resets_at_utc_session_boundary(self):
        self._advance(23, 100.0, 100.5, 99.5)
        self._advance(24, 200.0, 200.5, 199.5)

        self.assertEqual(self.strategy._session_pv, 2000.0)
        self.assertEqual(self.strategy._session_volume, 10.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_vwap_cbc_reversal import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaVwapCbcReversal
V3_CONFIG = strategy_module.EmaVwapCbcReversalConfig
SIZING = V3_CLASS._quantity
SLUG = "ema-vwap-cbc-reversal"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False, False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else [])
             if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type="SIG",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type="SIG", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_long_stop_uses_actual_average_entry_and_latches():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0, signals=(True, False, True, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 95.01, 99.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, positions=[], pending=True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_v3_short_stop_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _market_bar(104.99, 99.0, 100.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_restart_position_stop_rebuilt_from_avg_px_open():
    # No in-memory state after restart: the stop derives from the cached position fill.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _market_bar(201.0, 190.0, 191.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_v3_reverse_cbc_closes_without_same_bar_reversal():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True, False, True))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_v3_no_entry_while_position_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False, False, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False, True, False))
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
