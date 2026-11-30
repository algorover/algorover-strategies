import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.reversal_ma_envelope import ReversalMaEnvelope, ReversalMaEnvelopeConfig


class ReversalMaEnvelopeTests(unittest.TestCase):
    def _config(self, **overrides) -> ReversalMaEnvelopeConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return ReversalMaEnvelopeConfig(**values)

    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = self._config(
            stochastic_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            ma_length=18,
            percent_shift=0.2,
            trade_reverse=False,
        )
        strategy = ReversalMaEnvelope(config)
        self.assertEqual(strategy.config.stochastic_length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.level, 50.0)
        self.assertEqual(strategy.config.ma_length, 18)
        self.assertEqual(strategy.config.percent_shift, 0.2)
        self.assertFalse(strategy.config.trade_reverse)

    def test_reversal_component_preserves_long_and_short_direction(self) -> None:
        long_strategy = ReversalMaEnvelope(
            self._config(stochastic_length=2, d_length=2, ma_length=20),
        )
        for high, low, close in [
            (60.0, 0.0, 40.0),
            (60.0, 0.0, 50.0),
            (60.0, 0.0, 60.0),
            (100.0, 0.0, 70.0),
        ]:
            long_strategy._update_signal(high=high, low=low, close=close)
        self.assertEqual(long_strategy._reversal_state, 1)

        short_strategy = ReversalMaEnvelope(
            self._config(stochastic_length=2, d_length=2, ma_length=20),
        )
        for high, low, close in [
            (100.0, 35.0, 60.0),
            (100.0, 35.0, 50.0),
            (100.0, 35.0, 40.0),
            (50.0, 0.0, 30.0),
        ]:
            short_strategy._update_signal(high=high, low=low, close=close)
        self.assertEqual(short_strategy._reversal_state, -1)

    def test_envelope_state_is_sticky_inside_bands(self) -> None:
        strategy = ReversalMaEnvelope(
            self._config(stochastic_length=20, ma_length=2, percent_shift=0.2),
        )
        strategy._update_signal(high=100.0, low=99.0, close=100.0)
        strategy._update_signal(high=102.0, low=100.0, close=101.0)
        self.assertEqual(strategy._envelope_state, 1)
        strategy._update_signal(high=101.0, low=100.0, close=100.6)
        self.assertEqual(strategy._envelope_state, 1)
        strategy._update_signal(high=101.0, low=98.0, close=99.0)
        self.assertEqual(strategy._envelope_state, -1)

    def test_combination_flattens_when_components_disagree(self) -> None:
        self.assertEqual(ReversalMaEnvelope._combine_states(1, 1), 1)
        self.assertEqual(ReversalMaEnvelope._combine_states(-1, -1), -1)
        self.assertEqual(ReversalMaEnvelope._combine_states(1, -1), 0)
        self.assertEqual(ReversalMaEnvelope._combine_states(1, 0), 0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = ReversalMaEnvelopeConfig(**strategy_values)
        ReversalMaEnvelope(config)

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 6, config.ma_length)


import json  # noqa: E402,F811
from pathlib import Path  # noqa: E402,F811

from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.reversal_ma_envelope import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.ReversalMaEnvelope
CONFIG_CLS = strategy_module.ReversalMaEnvelopeConfig
SIZE_METHOD = "_qty"
SLUG = "reversal-ma-envelope"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402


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


# --- Stop / latch / flip behaviour (stubbed engine) ---------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
PCT = float(_preset()["strategy"]["stop_loss_pct"])
BOUND = ["_apply_direction", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed"]


def _flow_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=PCT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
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
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(None, 100.0, 100.0 - PCT + 0.01, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0 - PCT, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and not _entries(calls)


def test_short_stop_from_actual_average_entry():
    stub, calls, _ = _flow_stub(short=True)
    stub._apply_direction(None, 100.0 + PCT - 0.01, 100.0, 100.0)
    assert calls == []
    stub._apply_direction(1, 100.0 + PCT, 100.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flow_stub(short=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    state["positions"], state["long"], state["pending"] = [], False, True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _flow_stub(long=True, avg_px_open=200.0)
    stub._apply_direction(None, 200.0, 200.0 * (100.0 - PCT) / 100.0, 190.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _flow_stub(long=True, open_positions=[])
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _flow_stub(short=True, avg_px_open=0.0)
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flow_stub(pending=True)
    stub._exit_pending = True
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert stub._exit_pending is False


def test_flat_signal_closes_reduce_only():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(0, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]


def test_same_side_signal_does_not_add_exposure_and_flat_enters():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub()
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


if __name__ == "__main__":
    unittest.main()
