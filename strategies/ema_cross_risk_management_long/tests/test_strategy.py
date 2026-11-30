import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cross_risk_management_long import (
    EmaCrossRiskManagementLong,
    EmaCrossRiskManagementLongConfig,
)
from strategies.ema_cross_risk_management_long.strategy import _EmaCrossSignals, _LongRiskLevels


class EmaCrossRiskManagementLongTests(unittest.TestCase):
    def _config(self, **overrides) -> EmaCrossRiskManagementLongConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return EmaCrossRiskManagementLongConfig(**values)

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = self._config(
            ema_length=20,
            stop_loss_pct=1.0,
            target_pct=2.0,
            trailing_stop_loss_pct=0.5,
        )
        self.assertEqual(config.ema_length, 20)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.target_pct, 2.0)
        self.assertEqual(config.trailing_stop_loss_pct, 0.5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = EmaCrossRiskManagementLongConfig(**values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.ema_length)
        self.assertGreater(config.order_fraction, 0.0)

    def test_ema_crosses_preserve_long_only_signal_direction(self) -> None:
        signals = _EmaCrossSignals(period=3)
        results = [signals.update(close) for close in (3.0, 2.0, 1.0, 3.0, 1.0)]
        self.assertEqual(results[3], (True, False))
        self.assertEqual(results[4], (False, True))

    def test_risk_levels_preserve_fixed_percentages_and_trailing_ratchet(self) -> None:
        risk = _LongRiskLevels(stop_pct=1.0, target_pct=2.0, trailing_pct=0.5)
        risk.start(entry_price=100.0, close=100.0)
        self.assertEqual(risk.stop, 99.0)
        self.assertEqual(risk.target, 102.0)
        self.assertEqual(risk.trailing, 99.5)
        risk.update_trailing(104.0)
        raised_trailing = risk.trailing
        risk.update_trailing(101.0)
        self.assertEqual(risk.trailing, raised_trailing)
        self.assertTrue(risk.hit(low=raised_trailing, high=101.0))
        self.assertTrue(risk.hit(low=100.0, high=102.0))

    def test_discovery_resolves_single_strategy_pair(self) -> None:
        descriptor = resolve_strategy(
            "ema_cross_risk_management_long",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaCrossRiskManagementLong)
        self.assertIs(descriptor.config_cls, EmaCrossRiskManagementLongConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.ema_cross_risk_management_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = EmaCrossRiskManagementLong._qty(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-cross-risk-management-long"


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


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, open=_price(open_), high=_price(high),
                           low=_price(low), close=_price(close))


def _bar_stub(*, long=False, pending=False, signals=(False, False), positions=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": positions if positions is not None else
             ([SimpleNamespace(avg_px_open=100.0)] if long else [])}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _signals=SimpleNamespace(update=lambda close: signals),
        _risk=_LongRiskLevels(cfg["stop_loss_pct"], cfg["target_pct"], cfg["trailing_stop_loss_pct"]),
        _position_observed=False, _entry_submitted=False, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_start_risk", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(EmaCrossRiskManagementLong, name), stub))
    return stub, calls, state


def test_own_entry_keeps_source_first_bar_open_anchor():
    stub, calls, _ = _bar_stub(long=True)
    stub._entry_submitted = True
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(200.0, 201.0, 199.0, 200.0))
    assert stub._risk.stop == pytest.approx(198.0) and calls == []


def test_restart_rebuilds_stop_from_average_entry_and_exits():
    stub, calls, _ = _bar_stub(long=True)
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(110.0, 101.0, 99.5, 100.5))
    assert stub._risk.stop == pytest.approx(99.0) and stub._risk.target == pytest.approx(102.0)
    assert calls == []
    # The stop rebuilt from avg_px_open (not the bar open 110) is breached next bar.
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(100.0, 100.5, 98.9, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_closes_through_latch():
    stub, calls, _ = _bar_stub(long=True, positions=[])
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(100.0, 101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_hit_latches_until_flat_without_pending_then_allows_entry():
    stub, calls, state = _bar_stub(long=True, signals=(True, False))
    stub._entry_submitted = True
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(100.0, 100.5, 99.8, 100.0))
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(100.0, 100.5, 98.9, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["long"], state["pending"] = False, True
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(99.0, 99.5, 98.5, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(99.0, 99.5, 98.5, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 99.0)


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    stub._entry_submitted = True
    EmaCrossRiskManagementLong.on_bar(stub, _market_bar(100.0, 100.5, 99.8, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    EmaCrossRiskManagementLong.on_bar(stub2, _market_bar(100.0, 100.5, 99.8, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaCrossRiskManagementLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"trailing_stop_loss_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossRiskManagementLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCrossRiskManagementLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["trailing_stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
