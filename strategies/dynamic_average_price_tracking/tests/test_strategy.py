import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_average_price_tracking import DynamicAveragePriceTracking
from strategies.dynamic_average_price_tracking import DynamicAveragePriceTrackingConfig


class DynamicAveragePriceTrackingTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct(self) -> None:
        config = DynamicAveragePriceTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            target_loss_pct=10.0,
            take_profit_pct=10.0,
            average_down_pct=50.0,
            sma_period=20,
            max_average_down_entries=4,
            warmup_days=1,
        )
        self.assertEqual(float(config.target_loss_pct), 10.0)
        self.assertEqual(float(config.take_profit_pct), 10.0)
        self.assertEqual(float(config.average_down_pct), 50.0)
        self.assertEqual(int(config.sma_period), 20)

    def test_sma_crossover_preserves_long_direction(self) -> None:
        closes: deque[float] = deque(maxlen=4)
        signals = [
            DynamicAveragePriceTracking.sma_crossover_signal(closes, close, 3)
            for close in (3.0, 2.0, 1.0, 3.0)
        ]
        self.assertEqual(signals, [False, False, False, True])

    def test_average_down_uses_floor_of_current_holdings(self) -> None:
        self.assertEqual(DynamicAveragePriceTracking.average_down_quantity(11.0, 50.0), 5)
        self.assertEqual(DynamicAveragePriceTracking.average_down_quantity(1.0, 50.0), 0)

    def test_take_profit_is_based_on_average_entry(self) -> None:
        self.assertAlmostEqual(DynamicAveragePriceTracking.take_profit_level(100.0, 10.0), 110.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DynamicAveragePriceTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dynamic_average_price_tracking import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
S = DynamicAveragePriceTracking


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(multiplier=2.0, **overrides):
    cfg = {**_preset()["strategy"], **overrides}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        _average_down_entries=0,
        instrument=SimpleNamespace(multiplier=multiplier, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    stub.add_multiplier_bound = MethodType(S.add_multiplier_bound, stub)
    return stub


def _snapshot(stub, equity, gross, reserved):
    return SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    with patch.object(strategy_module, "account_exposure_snapshot",
                      return_value=_snapshot(stub, equity, gross, reserved)) as reader:
        result = S._qty(stub, 100.0, **kwargs)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-average-price-tracking"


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


def test_add_reproduces_source_quantity_and_counts_existing_gross(capsys):
    stub = _sizing_stub(multiplier=1.0)
    submitted = []
    stub._qty = lambda price, strategy_size_multiplier=1.0: S._qty(
        stub, price, strategy_size_multiplier=strategy_size_multiplier)
    stub._submit_buy = submitted.append
    # Position 100 units at 90: source add is floor(100 * 0.5) = 50 units (multiplier 0.45).
    with patch.object(strategy_module, "account_exposure_snapshot",
                      return_value=_snapshot(stub, None, 9000.0, 0.0)):
        assert S._submit_add(stub, 50.0, 90.0) is True
    assert float(submitted[0]) == pytest.approx(50.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Gross already near the envelope: the same add is rejected and not submitted.
    cap = stub.config.initial_capital * stub.config.max_equivalent_leverage
    with patch.object(strategy_module, "account_exposure_snapshot",
                      return_value=_snapshot(stub, None, cap - 1000.0, 0.0)):
        assert S._submit_add(stub, 50.0, 90.0) is False
    assert len(submitted) == 1
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_add_multiplier_is_capped_by_static_bound(capsys):
    stub = _sizing_stub(multiplier=1.0)
    stub._average_down_entries = 3
    seen = []
    stub._qty = lambda price, strategy_size_multiplier=1.0: seen.append(strategy_size_multiplier) or 1.0
    stub._submit_buy = lambda q: None
    assert S._submit_add(stub, 10_000.0, 100.0) is True
    assert seen == [pytest.approx(0.5 * 1.5 ** 3)]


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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=True, pending=False, avg=100.0, qty=10.0, entries=0, add_ok=True,
              crossed=False, open_positions=None):
    calls = []
    position = SimpleNamespace(avg_px_open=avg, quantity=SimpleNamespace(as_double=lambda: qty))
    positions = [position] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _average_down_entries=entries, _had_long_position=long, _exit_pending=False,
        _advance=lambda bar: crossed,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_add=lambda q, price: calls.append(("add", q, price)) or add_ok,
        _qty=lambda price: 1.0,
        _submit_buy=lambda q: calls.append(("buy", q)),
    )
    for name in ("_stop_hit", "_latch_exit", "_position_snapshot"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    stub.take_profit_level = S.take_profit_level
    stub.average_down_quantity = S.average_down_quantity
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_last_allowed_add_succeeds_and_next_is_not_submitted():
    stub, calls, _ = _bar_stub(entries=3)
    S.on_bar(stub, _market_bar(91.0, 89.0, 90.0))
    assert calls == [("add", 5.0, 90.0)] and stub._average_down_entries == 4
    S.on_bar(stub, _market_bar(91.0, 89.0, 90.0))
    assert calls == [("add", 5.0, 90.0)] and stub._average_down_entries == 4


def test_rejected_add_does_not_consume_counter():
    stub, calls, _ = _bar_stub(entries=1, add_ok=False)
    S.on_bar(stub, _market_bar(91.0, 89.0, 90.0))
    assert calls == [("add", 5.0, 90.0)] and stub._average_down_entries == 1


def test_stop_loss_closes_reduce_only_and_latches_before_adds():
    stub, calls, state = _bar_stub(entries=0)
    S.on_bar(stub, _market_bar(80.0, 75.0, 76.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still latched while orders pend after flat: no entry even on a crossover.
    stub2, calls2, _ = _bar_stub(long=False, pending=True, crossed=True)
    stub2._exit_pending = True
    S.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert stub2._exit_pending is True and not [c for c in calls2 if c[0] == "buy"]
    stub2._has_pending = lambda: False
    S.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert stub2._exit_pending is False and calls2[-1] == ("buy", 1.0)


def test_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(avg=100.0)
    S.on_bar(stub, _market_bar(80.0, 75.01, 80.0))
    assert ("close", INSTRUMENT, True) not in calls
    stub2, calls2, _ = _bar_stub(avg=100.0)
    S.on_bar(stub2, _market_bar(80.0, 75.0, 80.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(open_positions=[])
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(avg=100.0)
    S.on_bar(stub, _market_bar(110.5, 99.0, 105.0))
    assert calls == [("close", INSTRUMENT, True)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicAveragePriceTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_average_down_entries": 5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 10.0},
    {"average_down_pct": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicAveragePriceTracking(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicAveragePriceTracking(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
