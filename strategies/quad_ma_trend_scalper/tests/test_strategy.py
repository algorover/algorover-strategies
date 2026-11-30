import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.quad_ma_trend_scalper import QuadMaTrendScalper
from strategies.quad_ma_trend_scalper import QuadMaTrendScalperConfig
from strategies.quad_ma_trend_scalper.strategy import _MovingAverage
from strategies.quad_ma_trend_scalper.strategy import _signal_flags


class QuadMaTrendScalperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = QuadMaTrendScalperConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            exponential=False,
            long_exponential=True,
            source="close",
            fast_length=13,
            slow_length=21,
            long_length1=54,
            long_length2=84,
        )
        strategy = QuadMaTrendScalper(config)

        self.assertFalse(strategy.config.exponential)
        self.assertTrue(strategy.config.long_exponential)
        self.assertEqual(strategy._ma4.length, 84)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = QuadMaTrendScalperConfig(
            **values,
            instrument_id=instrument_id,
            bar_type=bar_type,
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.long_length2))
        self.assertGreater(int(config.slow_length), int(config.fast_length))

    def test_signal_direction_and_exit_crosses(self):
        self.assertEqual(
            _signal_flags((10.0, 11.0, 13.0), (12.0, 11.0, 10.0, 11.5)),
            (True, False, False, True),
        )
        self.assertEqual(
            _signal_flags((12.0, 11.0, 9.0), (10.0, 11.0, 12.0, 10.5)),
            (False, True, True, False),
        )

    def test_moving_average_variants_match_expected_seed(self):
        sma = _MovingAverage(3, exponential=False)
        ema = _MovingAverage(3, exponential=True)
        self.assertEqual([sma.update(value) for value in (1.0, 2.0, 3.0)], [None, None, 2.0])
        self.assertEqual([ema.update(value) for value in (1.0, 2.0, 3.0, 5.0)], [None, None, 2.0, 3.5])

    def test_sma_branch_retains_source_ma4_length_behavior(self):
        config = QuadMaTrendScalperConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            long_exponential=False,
            long_length1=54,
            long_length2=84,
        )
        strategy = QuadMaTrendScalper(config)

        self.assertEqual(strategy._ma4.length, 54)

    def test_invalid_source_is_rejected(self):
        config = QuadMaTrendScalperConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            source="median",
        )
        with self.assertRaisesRegex(ValueError, "Unsupported bar source"):
            QuadMaTrendScalper(config)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.quad_ma_trend_scalper import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.QuadMaTrendScalper
SLUG = "quad-ma-trend-scalper"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.QuadMaTrendScalperConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.03},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.001},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




OTHER_BAR = BarType.from_str(V3_INSTRUMENT + "-12-HOUR-LAST-EXTERNAL")
BOUND = ("_stop_hit", "_latch_exit", "_is_flat", "_strategy_entry", "_bracket_hit", "_restore_brackets", "_restore_bracket", "_restore_take_profit", "_restore_stops", "_bracket_levels",
         "_manage_brackets", "_manage_exits", "_arm_brackets", "_arm_bracket", "_arm_entry", "_clear_brackets",
         "_clear_bracket", "_reset_position_state", "_open", "_risk_exit", "_partial_close")


def _v3stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **attrs):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=10.0, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: raw),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    for name in BOUND:
        if hasattr(CLS, name):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def _mbar(high, low, close, bar_type=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=bar_type or V3_BAR, high=value(high), low=value(low),
                           close=value(close), open=value(close), volume=value(1.0), ts_event=0)


def _closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


LONG_SIG, SHORT_SIG, NO_SIG = (True, False, False, False), (False, False, True, False), (False, False, False, False)
STOP_PCT = 10.0


def _fstub(signals, **kw):
    return _v3stub(_advance=lambda bar: signals, **kw)


def test_flat_long_signal_enters():
    stub, calls, _ = _fstub(LONG_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flat_short_signal_enters():
    stub, calls, _ = _fstub(SHORT_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _fstub(LONG_SIG, short=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.5))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    CLS.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state = _fstub(SHORT_SIG, long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _fstub(SHORT_SIG, long=True)
    CLS.on_bar(stub2, _mbar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    CLS.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_from_actual_average_entry_latches_without_reversal():
    stub, calls, _ = _fstub(SHORT_SIG, long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(101.0, 100.0 - STOP_PCT + 0.01, 95.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _fstub(SHORT_SIG, long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(101.0, 100.0 - STOP_PCT, 95.0))
    assert calls == LATCHED and stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_boundary():
    stub, calls, _ = _fstub(NO_SIG, short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(100.0 + STOP_PCT - 0.01, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _mbar(100.0 + STOP_PCT, 99.0, 100.0))
    assert calls == LATCHED


def test_restart_position_without_strategy_record_is_latched_closed():
    stub, calls, _ = _fstub(NO_SIG, long=True, open_positions=[])
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _fstub(NO_SIG, long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _mbar(201.0, 2 * (100.0 - STOP_PCT) + 0.01, 190.0))
    assert calls == []
    CLS.on_bar(stub, _mbar(201.0, 2 * (100.0 - STOP_PCT), 190.0))
    assert calls == LATCHED


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _fstub(LONG_SIG, pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _fstub(LONG_SIG, long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []


def test_exit_cross_closes_reduce_only_without_entry():
    stub, calls, _ = _fstub((False, True, False, False), long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
