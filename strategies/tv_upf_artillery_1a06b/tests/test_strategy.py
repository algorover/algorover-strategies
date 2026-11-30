import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_upf_artillery_1a06b import UpfArtillery1a06bConfig, UpfArtillery1a06b


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = UpfArtillery1a06bConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.piv_left, 3)
        UpfArtillery1a06b(c)

    def test_warmup_bars_do_not_raise(self) -> None:
        import unittest.mock as mock
        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity
        c = UpfArtillery1a06bConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        s = UpfArtillery1a06b(c)
        inst = type(
            "I",
            (),
            {
                "multiplier": 1.0,
                "min_quantity": 0.001,
                "min_notional": 5.0,
                "make_qty": lambda self, x, round_down=True: x,
            },
        )()
        object.__setattr__(s, "instrument", inst)

        class _P:
            def is_net_long(self, _):
                return False

            def is_net_short(self, _):
                return False

            def is_net_flat(self, _):
                return True

        with mock.patch.object(UpfArtillery1a06b, "portfolio", new_callable=mock.PropertyMock) as pf:
            pf.return_value = _P()
            for i in range(80):
                b = Bar(
                    c.bar_type,
                    Price.from_str("100"),
                    Price.from_str("101"),
                    Price.from_str("99"),
                    Price.from_str("100.5"),
                    Quantity.from_str("1"),
                    i,
                    i,
                )
                s.on_bar(b)




if __name__ == "__main__":
    unittest.main()
