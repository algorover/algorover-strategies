from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.highest_high_lowest_low_stop as package
from strategies.highest_high_lowest_low_stop.strategy import HighestHighLowestLowStopConfig
from strategies.highest_high_lowest_low_stop.strategy import close_sequence_signal
from strategies.highest_high_lowest_low_stop.strategy import trailing_stop


class CloseSequenceSignalTest(unittest.TestCase):
    def test_four_rising_closes_enter_long(self) -> None:
        self.assertEqual(close_sequence_signal([10.0, 11.0, 12.0, 13.0]), OrderSide.BUY)

    def test_four_falling_closes_enter_short(self) -> None:
        self.assertEqual(close_sequence_signal([13.0, 12.0, 11.0, 10.0]), OrderSide.SELL)

    def test_equal_or_non_monotonic_closes_do_not_signal(self) -> None:
        self.assertIsNone(close_sequence_signal([10.0, 11.0, 11.0, 12.0]))
        self.assertIsNone(close_sequence_signal([10.0, 12.0, 11.0, 13.0]))


class TrailingStopTest(unittest.TestCase):
    def test_long_stop_uses_previous_lows_and_excludes_current_bar(self) -> None:
        result = trailing_stop(
            [20.0, 21.0, 22.0, 23.0],
            [10.0, 8.0, 9.0, 1.0],
            is_long=True,
            highest_lookback=2,
            lowest_lookback=3,
        )
        self.assertEqual(result, 8.0)

    def test_short_stop_uses_previous_highs_and_excludes_current_bar(self) -> None:
        result = trailing_stop(
            [20.0, 24.0, 22.0, 99.0],
            [10.0, 9.0, 8.0, 7.0],
            is_long=False,
            highest_lookback=3,
            lowest_lookback=2,
        )
        self.assertEqual(result, 24.0)

    def test_stop_waits_for_complete_lookback(self) -> None:
        self.assertIsNone(
            trailing_stop(
                [20.0, 21.0, 22.0],
                [10.0, 9.0, 8.0],
                is_long=True,
                highest_lookback=3,
                lowest_lookback=3,
            )
        )


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_source_numeric_defaults(self) -> None:
        config = HighestHighLowestLowStopConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.highest_lookback, 20)
        self.assertEqual(config.lowest_lookback, 20)
        self.assertEqual(config.warmup_days, 2)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.highest_high_lowest_low_stop import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.HighestHighLowestLowStop
CONFIG_CLS = strategy_module.HighestHighLowestLowStopConfig
SIZE_METHOD = "_qty"
SLUG = "highest-high-lowest-low-stop"
LEGACY_NOTIONAL = 0.639
INVALID = [{"order_fraction": 0.08}, {"highest_lookback": 1},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = []

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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






# --- Resting stop / exit-latch behaviour (stubbed engine) ----------------------------
from collections import deque  # noqa: E402

from nautilus_trader.model.enums import OrderType  # noqa: E402

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
INSTRUMENT = "TEST-PERP.BINANCE"
BOUND = ["_latch_exit", "_stop_price", "_sync_stop", "_adopt_stop", "_position_quantity",
         "_clear_stale_stop"]


def _b(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, side=0, qty=1.5, history=40, open_orders=None, pending=False):
    calls = []
    state = {"long": side == 1, "short": side == -1,
             "positions": [SimpleNamespace(quantity=qty)] if side else [],
             "orders": list(open_orders or [])}
    stub = SimpleNamespace(
        id="S-1", stop_order=None, _exit_pending=False,
        bars=deque([_b(110.0, 90.0, 100.0) for _ in range(history)], maxlen=31),
        instrument=SimpleNamespace(make_price=lambda p: round(p, 2),
                                   make_qty=lambda raw, round_down=False: int(raw * 100) / 100),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, highest_lookback=30,
                               lowest_lookback=20),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"]),
        order_factory=SimpleNamespace(stop_market=lambda **kw: SimpleNamespace(is_open=True, **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        modify_order=lambda order, **kw: calls.append(("modify", order, kw)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _has_orders=lambda: pending or bool(state["orders"]),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
        log=SimpleNamespace(warning=lambda msg: None),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_entry_waits_for_stop_lookback():
    stub, calls, _ = _stub(history=10)
    for close in (101.0, 102.0, 103.0):
        stub.bars.append(_b(close + 1, close - 1, close))
    Strategy.on_bar(stub, _b(105.0, 103.0, 104.0))
    assert not _entries(calls)
    stub, calls, _ = _stub(history=40)
    for close in (101.0, 102.0, 103.0):
        stub.bars.append(_b(close + 1, close - 1, close))
    Strategy.on_bar(stub, _b(105.0, 103.0, 104.0))
    assert _entries(calls) == [("enter", OrderSide.BUY, 104.0)]


def test_long_stop_rests_reduce_only_for_actual_quantity():
    stub, calls, _ = _stub(side=1, qty=1.5)
    Strategy.on_bar(stub, _b(110.0, 95.0, 100.0))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1
    order = submits[0]
    assert order.reduce_only is True and order.order_side == OrderSide.SELL
    assert order.quantity == 1.5 and order.trigger_price == 90.0


def test_restart_adopts_existing_stop_instead_of_stacking():
    resting = SimpleNamespace(order_type=OrderType.STOP_MARKET, is_reduce_only=True, is_open=True,
                              trigger_price=88.0, quantity=1.5)
    stub, calls, _ = _stub(side=1, qty=1.5, open_orders=[resting])
    Strategy.on_bar(stub, _b(110.0, 95.0, 100.0))
    assert not [c for c in calls if c[0] == "submit"]
    assert calls == [("modify", resting, {"quantity": 1.5, "trigger_price": 90.0})]
    assert stub.stop_order is resting


def test_restart_without_stop_history_closes_via_latch():
    stub, calls, _ = _stub(side=-1, history=5)
    Strategy.on_bar(stub, _b(110.0, 95.0, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_close_through_stop_level_closes_via_latch():
    stub, calls, _ = _stub(side=-1)
    Strategy.on_bar(stub, _b(111.0, 95.0, 110.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "submit"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    for close in (101.0, 102.0, 103.0):
        stub.bars.append(_b(close + 1, close - 1, close))
    Strategy.on_bar(stub, _b(105.0, 103.0, 104.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_orders = lambda: False
    stub.bars.clear()
    Strategy.on_bar(stub, _b(105.0, 103.0, 104.0))
    assert stub._exit_pending is False


if __name__ == "__main__":
    unittest.main()
