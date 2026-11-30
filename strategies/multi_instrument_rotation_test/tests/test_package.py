"""Repository metadata validation, without fabricating replay evidence."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts/publishing'))
if os.environ.get('ALGOROVER_TEST_CORE_SOURCE'):
    sys.path.insert(0, str(Path(os.environ['ALGOROVER_TEST_CORE_SOURCE']).resolve()))
from dataset_archive import strategy_source_sha256
from strategy_artifacts.core import (
    PublishError, directory_entries, load_exchange_compatibility,
    validate_manifest_v2_extensions, validate_venue_support, validate_translations,
    validate_candidate, validate_package_contents,
)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.entries = directory_entries(PACKAGE)
        self.manifest = json.loads(self.entries['marketplace.json'])
        self.preset = json.loads(self.entries['configs/default.json'])

    def test_package_extensions_compatibility_translations(self):
        validate_package_contents(self.entries)
        validate_manifest_v2_extensions(self.manifest,self.preset,entries=self.entries)
        validate_venue_support(self.manifest,self.entries)
        validate_translations(self.manifest['translations'])
        load_exchange_compatibility(PACKAGE.name,PACKAGE)

    def test_manifest_declares_the_usdt_contract_every_leg_requires(self):
        # EP-581：每条腿启动时只接受 USDT 报价及结算，清单声明让 Runtime 在准入处就拒绝 USDC/USD 交易所。
        self.assertEqual(self.manifest['execution_currency_requirements'],{'quote':'USDT','settlement':'USDT'})

    def test_identity_matches_all_final_source_and_preset_bytes(self):
        admission=self.manifest['v2_admission']
        self.assertEqual(admission['strategy_source_sha256'],strategy_source_sha256(self.entries))
        self.assertEqual(admission['preset_sha256'],hashlib.sha256(self.entries['configs/default.json']).hexdigest())

    def test_venues_are_alternatives_not_simultaneous_accounts(self):
        bt=self.preset['backtest']
        for choice,values in [('BINANCE',dict(strategy=self.preset['strategy'],**bt)),('OKX',bt['venue_variants']['OKX'])]:
            self.assertEqual(set(values['venues']),{choice})
            ids=values['strategy']['instrument_ids']
            self.assertEqual(len(ids),3)
            self.assertEqual({i.rsplit('.',1)[1] for i in ids},{choice})
            self.assertEqual([m['instrument_id'] for m in values['markets']],ids)
            self.assertEqual([m['bar_type'] for m in values['markets']],values['strategy']['bar_types'])

    def test_no_fake_historical_metrics_or_publication_admission(self):
        self.assertEqual(self.manifest['distribution'],'none')
        self.assertTrue(self.manifest['benchmark']['run_id'])
        self.assertEqual(self.manifest['v2_admission']['consumption_status'], 'research_only')
        self.assertTrue(all(check['result'] == 'pending' for check in self.manifest['v2_admission']['checks'].values()))
        validate_candidate(PACKAGE.name,PACKAGE)

    def test_all_parameters_have_single_preset_authority(self):
        definitions={d['name']:d for d in self.manifest['parameter_definitions']}
        self.assertEqual(set(definitions),set(self.preset['strategy']))
        self.assertFalse(definitions['max_total_exposure_fraction']['editable'])
        self.assertEqual(definitions['instrument_ids']['value_type'],'array')

    def test_opening_uses_shared_exposure_and_no_cross_symbol_fallback(self):
        source=ast.parse((PACKAGE/'execution.py').read_text())
        call=next(n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision')
        args={x.arg:x.value for x in call.keywords}
        for name in ('current_equity','current_gross_exposure','reserved_open_order_exposure'):
            self.assertIsInstance(args[name],ast.Attribute)
            self.assertEqual(args[name].value.id,'snapshot')
        source=ast.parse((PACKAGE/'strategy.py').read_text())
        call=next(n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='account_exposure_snapshot')
        self.assertEqual(call.keywords,[])
        self.assertEqual(ast.unparse(call.args[-1]),'self.config.instrument_ids')
