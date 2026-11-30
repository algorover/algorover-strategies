import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_trend_crossover import (
    DualMovingAverageTrendCrossover,
    DualMovingAverageTrendCrossoverConfig,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageTrendCrossoverConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_period=9,
            long_period=21,
        )
        strategy = DualMovingAverageTrendCrossover(config)
        self.assertEqual(strategy.config.short_period, 9)
        self.assertEqual(strategy.config.long_period, 21)

    def test_crossover_direction_and_equality_semantics(self) -> None:
        self.assertEqual(
            DualMovingAverageTrendCrossover._cross_signals(10, 10, 11, 10),
            (True, False),
        )
        self.assertEqual(
            DualMovingAverageTrendCrossover._cross_signals(10, 10, 9, 10),
            (False, True),
        )
        self.assertEqual(
            DualMovingAverageTrendCrossover._cross_signals(9, 10, 9.5, 10),
            (False, False),
        )

    def test_recommended_preset_is_consistent_and_loadable(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DualMovingAverageTrendCrossoverConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        self.assertLess(config.short_period, config.long_period)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_rejects_invalid_period_order(self) -> None:
        config = DualMovingAverageTrendCrossoverConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_period=21,
            long_period=9,
        )
        with self.assertRaisesRegex(ValueError, "short_period"):
            DualMovingAverageTrendCrossover(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dual_moving_average_trend_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = DualMovingAverageTrendCrossover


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
        result = CLS._entry_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    # Larger fraction so rounding to 0.01 does not hide linearity.
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, order_fraction=0.1,
                             max_total_exposure_fraction=0.12))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, order_fraction=0.1,
                             max_total_exposure_fraction=0.12))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-trend-crossover"
    preset = _size(_sizing_stub())
    _event(capsys)
    assert preset == pytest.approx(100000.0 * 0.00061133 / 200.0, abs=0.01)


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


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if open_positions is None
                              else open_positions),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def test_stop_loss_uses_scaled_actual_average_entry():
    stub, calls = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_bearish_cross_closes_reduce_only():
    stub, calls = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub, _market_bar(99.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    CLS.on_bar(stub, _market_bar(100.0, 101.0))
    assert calls[-1] == ("enter", 101.0)


def test_buy_signal_does_not_add_to_open_position():
    stub, calls = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageTrendCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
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
    # Legacy fixed 1 HYPE at the benchmark-window median close 61.133.
    assert strategy.config.leverage * strategy.config.order_fraction * 100000.0 == pytest.approx(61.133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
