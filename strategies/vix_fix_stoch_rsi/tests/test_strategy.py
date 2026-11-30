import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vix_fix_stoch_rsi import VixFixStochRsi, VixFixStochRsiConfig
from strategies.vix_fix_stoch_rsi.strategy import entry_signal, exit_signal


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = VixFixStochRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            stoch_length=14,
            stoch_overbought=80.0,
            stoch_oversold=20.0,
            smooth_k=3,
            smooth_d=3,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            wvf_lookback=22,
            band_length=20,
            band_multiplier=2.0,
            percentile_lookback=50,
            percentile_factor=0.85,
            long_term_lookback=40,
            medium_term_lookback=14,
            price_strength=3,
            order_fraction=0.03,
            max_entries=9,
            warmup_days=90,
        )
        strategy = VixFixStochRsi(config)
        self.assertEqual(strategy.config.stoch_length, 14)
        self.assertEqual(strategy.config.max_entries, 9)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = VixFixStochRsiConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            }
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.percentile_lookback)

    def test_filtered_entry(self):
        self.assertTrue(
            entry_signal(
                open_price=90.0,
                high_previous=95.0,
                low=91.0,
                low_previous=90.0,
                close=100.0,
                close_previous=94.0,
                close_strength=99.0,
                close_long_term=110.0,
                close_medium_term=105.0,
                wvf=4.0,
                upper_band=5.0,
                range_high=6.0,
                previous_wvf=9.0,
                previous_upper_band=8.0,
                previous_range_high=10.0,
            )
        )

    def test_aggressive_entry(self):
        self.assertTrue(
            entry_signal(
                open_price=95.0,
                high_previous=110.0,
                low=90.0,
                low_previous=91.0,
                close=100.0,
                close_previous=96.0,
                close_strength=99.0,
                close_long_term=110.0,
                close_medium_term=105.0,
                wvf=7.0,
                upper_band=5.0,
                range_high=6.0,
                previous_wvf=9.0,
                previous_upper_band=8.0,
                previous_range_high=10.0,
            )
        )

    def test_exit_requires_overbought_crossover(self):
        self.assertTrue(
            exit_signal(previous_k=79.0, previous_d=80.0, k=82.0, d=81.0, overbought=80.0)
        )
        self.assertFalse(
            exit_signal(previous_k=70.0, previous_d=71.0, k=72.0, d=71.5, overbought=80.0)
        )

    def test_discovery(self):
        descriptor = resolve_strategy("vix_fix_stoch_rsi", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, VixFixStochRsi)
        self.assertIs(descriptor.config_cls, VixFixStochRsiConfig)

    def test_package_exports_exactly_one_pair(self):
        import strategies.vix_fix_stoch_rsi as package

        self.assertEqual(package.__all__, ["VixFixStochRsi", "VixFixStochRsiConfig"])



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.vix_fix_stoch_rsi import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VixFixStochRsi
CfgCls = strategy_module.VixFixStochRsiConfig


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
        result = Cls._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(10000.0 * 1.0 * 0.03 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(10000.0 * 2.0 * 0.03 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "vix-fix-stoch-rsi"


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


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * (cfg.max_entries - 1), reserved=cfg.max_total_exposure_fraction * cfg.initial_capital - leg * (cfg.max_entries - 1)) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2},
    {"max_entries": 12}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(300.0)
    assert strategy.config.order_fraction * strategy.config.max_entries <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """Minimal on_bar harness with a fake portfolio/cache."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, record=True, entry=False, exit_=False):
        self.calls = []
        self.state = {"qty": qty, "pending": pending}
        cfg = _config()
        inst = cfg.instrument_id
        state = self.state

        class _Portfolio:
            def is_net_long(self, _):
                return state["qty"] > 0

            def is_flat(self, _):
                return state["qty"] == 0

        class _Cache:
            def positions_open(self, **_):
                return [SimpleNamespace(avg_px_open=avg)] if state["qty"] and record else []

            def orders_open(self, **_):
                return [1] if state["pending"] else []

            def orders_inflight(self, **_):
                return []

        stub = SimpleNamespace(
            id="S-1", config=cfg, instrument=object(), signal_bar_type=cfg.bar_type,
            portfolio=_Portfolio(), cache=_Cache(), _entry_count=0, _exit_pending=False,
            _advance=lambda bar, trade: (entry, exit_),
            cancel_all_orders=lambda i: self.calls.append(("cancel",)),
            close_all_positions=lambda i, reduce_only: self.calls.append(("close", reduce_only)),
            _enter=lambda price: self.calls.append(("enter", price)) or True,
        )
        for name in ("_stop_hit", "_latch_exit", "_has_pending"):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
        assert inst == cfg.instrument_id
        self.stub = stub

    def bar(self, low, close=100.0):
        bar = SimpleNamespace(bar_type=self.stub.config.bar_type,
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        Cls.on_bar(self.stub, bar)


def test_percent_stop_closes_reduce_only_and_latches_until_flat():
    h = _Harness(qty=1.0, avg=100.0, entry=True)
    h.bar(low=90.0, close=91.0)  # 90 * 100 <= 100 * (100 - 10)
    assert h.calls == [("cancel",), ("close", True)]
    assert h.stub._exit_pending is True
    h.calls.clear()
    h.bar(low=95.0)  # still open: keep closing, never enter
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.state["pending"] = True
    h.calls.clear()
    h.bar(low=95.0)
    assert ("enter", 100.0) not in h.calls and h.stub._exit_pending is True
    h.state["pending"] = False
    h.calls.clear()
    h.bar(low=95.0)
    assert h.stub._exit_pending is False
    assert h.calls == [("cancel",), ("enter", 100.0)]


def test_stop_not_hit_above_level_and_pyramid_adds_until_source_limit():
    h = _Harness(qty=1.0, avg=100.0, entry=True)
    h.stub._entry_count = 8
    h.bar(low=90.01)
    assert h.calls == [("enter", 100.0)] and h.stub._entry_count == 9
    h.calls.clear()
    h.bar(low=95.0)
    assert h.calls == []  # max_entries reached


def test_restart_position_rebuilds_stop_from_avg_px_open():
    h = _Harness(qty=1.0, avg=200.0)
    assert h.stub._entry_count == 0
    h.bar(low=181.0)
    assert h.calls == [] and h.stub._entry_count == 1
    h.bar(low=180.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    h = _Harness(qty=1.0, record=False)
    h.bar(low=99.0)
    assert h.calls == [("cancel",), ("close", True)]
