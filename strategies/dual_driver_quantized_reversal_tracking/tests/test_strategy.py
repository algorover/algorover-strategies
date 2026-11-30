import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_driver_quantized_reversal_tracking import (
    DualDriverQuantizedReversalTracking,
)
from strategies.dual_driver_quantized_reversal_tracking import (
    DualDriverQuantizedReversalTrackingConfig,
)
from strategies.dual_driver_quantized_reversal_tracking.strategy import _KamaState
from strategies.dual_driver_quantized_reversal_tracking.strategy import _Reversal123State


class DualDriverQuantizedReversalTrackingTests(unittest.TestCase):
    def make_strategy(self, reverse: bool = False) -> DualDriverQuantizedReversalTracking:
        config = DualDriverQuantizedReversalTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            stoch_length=14,
            stoch_k_smoothing=1,
            stoch_d_length=3,
            stoch_level=50.0,
            kama_length=21,
            reverse=reverse,
        )
        return DualDriverQuantizedReversalTracking(config)

    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.stoch_length, 14)
        self.assertEqual(strategy.config.stoch_k_smoothing, 1)
        self.assertEqual(strategy.config.stoch_d_length, 3)
        self.assertEqual(strategy.config.stoch_level, 50.0)
        self.assertEqual(strategy.config.kama_length, 21)
        self.assertFalse(strategy.config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualDriverQuantizedReversalTrackingConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(document["backtest"]["days"], 90)

    def test_reversal_state_is_sticky_and_matches_pine_conditions(self) -> None:
        state = _Reversal123State(level=50.0)
        state.update(90.0, 60.0, 70.0)
        state.update(100.0, 60.0, 70.0)
        self.assertEqual(state.update(105.0, 60.0, 70.0), 1)
        self.assertEqual(state.update(96.0, 55.0, 65.0), 1)
        state.reset()
        state.update(100.0, 40.0, 30.0)
        state.update(90.0, 40.0, 30.0)
        self.assertEqual(state.update(85.0, 40.0, 30.0), -1)

    def test_kama_uses_source_seed_and_previous_close_direction(self) -> None:
        state = _KamaState(length=2)
        self.assertEqual(state.update(10.0), 0)
        self.assertEqual(state.update(11.0), 0)
        self.assertEqual(state.update(12.0), 1)
        expected = (0.666**2) * 12.0
        self.assertAlmostEqual(state.value, expected)
        self.assertTrue(state.initialized)

    def test_combined_signal_requires_agreement_and_honors_reverse(self) -> None:
        strategy = self.make_strategy()
        strategy._reversal.position = 1
        strategy._kama.position = -1
        self.assertEqual(strategy._combined_signal(), 0)
        strategy._kama.position = 1
        self.assertEqual(strategy._combined_signal(), 1)

        reversed_strategy = self.make_strategy(reverse=True)
        reversed_strategy._reversal.position = -1
        reversed_strategy._kama.position = -1
        self.assertEqual(reversed_strategy._combined_signal(), 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_driver_quantized_reversal_tracking import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = DualDriverQuantizedReversalTracking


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
        result = CLS._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "dual-driver-quantized-reversal-tracking"


def test_preset_fraction_reproduces_fixed_quantity_at_median_price():
    cfg = _preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional / 61.133 == pytest.approx(1.0, abs=1e-4)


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


def _bar_stub(*, long=False, short=False, pending=False, signal=0,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stopped_side=None,
        _advance=lambda bar: True,
        _combined_signal=lambda: signal,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_agreement_enters_and_neutral_closes():
    stub, calls, _ = _bar_stub(signal=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, signal=0)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("close", INSTRUMENT, True)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=1)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=1)
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    state2["pending"] = True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_boundaries_use_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stopped_side == OrderSide.BUY
    short, short_calls, _ = _bar_stub(short=True, signal=-1)
    CLS.on_bar(short, _market_bar(109.99, 99.0, 105.0))
    assert short_calls == []
    CLS.on_bar(short, _market_bar(110.0, 99.0, 105.0))
    assert short_calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_and_blocks_same_side_reentry():
    stub, calls, state = _bar_stub(pending=True, signal=1)
    stub._exit_pending = True
    stub._stopped_side = OrderSide.BUY
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    stub._combined_signal = lambda: 0
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._stopped_side is None
    stub._combined_signal = lambda: 1
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualDriverQuantizedReversalTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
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
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
