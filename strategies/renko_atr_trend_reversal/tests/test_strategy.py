import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.renko_atr_trend_reversal import RenkoAtrTrendReversal
from strategies.renko_atr_trend_reversal import RenkoAtrTrendReversalConfig
from strategies.renko_atr_trend_reversal.strategy import PineAtr
from strategies.renko_atr_trend_reversal.strategy import protective_exit
from strategies.renko_atr_trend_reversal.strategy import renko_step


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RenkoAtrTrendReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_length=10,
            stop_loss_pct=3.0,
            take_profit_pct=20.0,
            enable_shorts=True,
            warmup_days=2,
        )
        strategy = RenkoAtrTrendReversal(config)
        self.assertEqual(config.atr_length, 10)
        self.assertEqual(config.stop_loss_pct, 3.0)
        self.assertIsInstance(strategy, RenkoAtrTrendReversal)

    def test_pine_atr_uses_sma_seed_then_wilder_smoothing(self) -> None:
        atr = PineAtr(3)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertAlmostEqual(atr.update(15.0, 11.0, 14.0), 3.0)
        self.assertAlmostEqual(atr.update(16.0, 14.0, 15.0), 8.0 / 3.0)

    def test_renko_crossing_edges_match_source_direction(self) -> None:
        state = renko_step(
            bar_open=100.0,
            bar_close=110.0,
            atr=10.0,
            previous_open_source=0.0,
            previous_renko_open=0.0,
            previous_renko_close=0.0,
        )
        self.assertEqual(state[:3], (10.0, 0.0, 10.0))
        self.assertTrue(state[3])
        self.assertFalse(state[4])

        state = renko_step(
            bar_open=120.0,
            bar_close=80.0,
            atr=10.0,
            previous_open_source=100.0,
            previous_renko_open=90.0,
            previous_renko_close=100.0,
        )
        self.assertEqual(state[:3], (110.0, 100.0, 90.0))
        self.assertFalse(state[3])
        self.assertTrue(state[4])

    def test_protective_levels_work_for_both_directions(self) -> None:
        self.assertTrue(
            protective_exit(
                is_long=True,
                bar_open=100.0,
                bar_high=105.0,
                bar_low=96.0,
                stop_price=97.0,
                take_profit_price=120.0,
            ),
        )
        self.assertTrue(
            protective_exit(
                is_long=False,
                bar_open=100.0,
                bar_high=104.0,
                bar_low=90.0,
                stop_price=103.0,
                take_profit_price=80.0,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RenkoAtrTrendReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_length=strategy_data["atr_length"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            take_profit_pct=strategy_data["take_profit_pct"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            enable_shorts=strategy_data["enable_shorts"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 24, config.atr_length)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "renko_atr_trend_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RenkoAtrTrendReversal)
        self.assertIs(descriptor.config_cls, RenkoAtrTrendReversalConfig)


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

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.renko_atr_trend_reversal import strategy as strategy_module  # noqa: E402
from strategies.renko_atr_trend_reversal.strategy import RenkoAtrTrendReversal, RenkoAtrTrendReversalConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = RenkoAtrTrendReversal._quantity(stub, 100.0)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return RenkoAtrTrendReversalConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RenkoAtrTrendReversal(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RenkoAtrTrendReversal(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 0.1 HYPE at the median benchmark-window close 65.3145 (Binance 1d, 2026-06-13..2026-09-11).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        0.1 * 65.3145 / strategy.config.initial_capital, rel=0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("renko_atr_trend_reversal", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RenkoAtrTrendReversal
    assert descriptor.config_cls is RenkoAtrTrendReversalConfig


from strategies.renko_atr_trend_reversal.strategy import PineAtr as _PineAtr  # noqa: E402


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
          stop=None, take=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=3.0,
                               take_profit_pct=20.0, enable_shorts=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry=None, _stopping=False,
        _stop_price=stop, _take_profit_price=take, _renko_open=100.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price, stub._stop_price,
                                                 stub._take_profit_price)),
    )
    for name in ("_apply_protective_exit", "_rebuild_protection", "_latch_exit", "_clear_protection",
                 "_is_flat", "_open_or_reverse", "_protection_levels", "_advance"):
        setattr(stub, name, MethodType(getattr(RenkoAtrTrendReversal, name), stub))
    return stub, calls, state


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path_with_source_levels():
    stub, calls, _ = _stub()
    stub._open_or_reverse(OrderSide.BUY, 101.0, opposite_open=False)
    assert calls == [("enter", OrderSide.BUY, 101.0, pytest.approx(97.0), pytest.approx(120.0))]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(long=True)
    stub._open_or_reverse(OrderSide.SELL, 99.0, opposite_open=True)
    assert calls == [("close", INSTRUMENT, True)]
    state.update(positions=[], long=False)
    RenkoAtrTrendReversal.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.SELL, 99.0, pytest.approx(103.0), pytest.approx(80.0))
    assert stub._pending_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True)
    stub._open_or_reverse(OrderSide.SELL, 99.0, opposite_open=True)
    RenkoAtrTrendReversal.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True)
    stub2._open_or_reverse(OrderSide.SELL, 99.0, opposite_open=True)
    state2.update(positions=[], long=False, pending=True)
    RenkoAtrTrendReversal.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_source_stop_triggers_reduce_only_close_and_latch():
    stub, calls, _ = _stub(long=True, stop=97.0, take=120.0)
    assert stub._apply_protective_exit(100.0, 101.0, 97.01) is False
    assert calls == []
    assert stub._apply_protective_exit(100.0, 101.0, 97.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_levels_from_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=200.0)
    assert stub._apply_protective_exit(200.0, 205.0, 199.0) is False
    assert (stub._stop_price, stub._take_profit_price) == (pytest.approx(206.0), pytest.approx(160.0))
    assert stub._apply_protective_exit(200.0, 206.0, 199.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_strategy_position_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert stub._apply_protective_exit(100.0, 101.0, 99.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    assert stub._apply_protective_exit(100.0, 101.0, 99.0) is True
    state["pending"] = False
    assert stub._apply_protective_exit(100.0, 101.0, 99.0) is False
    assert stub._exit_pending is False


def _renko_bar():
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, open=value(100.0), high=value(110.0), low=value(100.0),
                           close=value(110.0))


def _advance_stub(**kwargs):
    stub, calls, state = _stub(**kwargs)
    stub._atr = _PineAtr(1)
    stub._open_source = stub._renko_open = stub._renko_close = 0.0
    return stub, calls, state


def test_buy_signal_bar_enters_when_flat():
    stub, calls, _ = _advance_stub()
    assert stub._advance(_renko_bar(), trade=True) == (True, False)
    assert calls[-1][:3] == ("enter", OrderSide.BUY, 110.0)


def test_protective_exit_blocks_same_bar_entry():
    stub, calls, _ = _advance_stub(short=True, stop=105.0, take=80.0)
    assert stub._advance(_renko_bar(), trade=True) == (True, False)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
