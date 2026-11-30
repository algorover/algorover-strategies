"""The package is a multi-venue candidate, never a claimed Live release."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

PACKAGE=Path(__file__).resolve().parents[1]
ROOT=PACKAGE.parents[1]
sys.path.insert(0,str(ROOT/'scripts/publishing'))
if os.environ.get('ALGOROVER_TEST_CORE_SOURCE'):
    sys.path.insert(0,str(Path(os.environ['ALGOROVER_TEST_CORE_SOURCE']).resolve()))
from dataset_archive import strategy_source_sha256
from strategy_artifacts.core import (
    PublishError,directory_entries,validate_manifest_v2_extensions,validate_venue_support,
    validate_translations,validate_package_contents,validate_candidate,load_exchange_compatibility,
)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.entries=directory_entries(PACKAGE)
        self.manifest=json.loads(self.entries['marketplace.json'])
        self.preset=json.loads(self.entries['configs/default.json'])

    def test_metadata_and_package_use_repository_validators(self):
        validate_package_contents(self.entries)
        validate_manifest_v2_extensions(self.manifest,self.preset,entries=self.entries)
        validate_venue_support(self.manifest,self.entries)
        validate_translations(self.manifest['translations'])
        load_exchange_compatibility(PACKAGE.name,PACKAGE)

    def test_source_identity_covers_all_python_files(self):
        a=self.manifest['v2_admission']
        self.assertEqual(a['strategy_source_sha256'],strategy_source_sha256(self.entries))
        self.assertEqual(a['preset_sha256'],hashlib.sha256(self.entries['configs/default.json']).hexdigest())

    def test_default_requires_both_venues_not_variants(self):
        b=self.preset['backtest'];c=self.preset['strategy']
        self.assertEqual(set(b['venues']),{'BINANCE','OKX'})
        self.assertNotIn('venue_variants',b)
        self.assertEqual([m['instrument_id'] for m in b['markets']],c['instrument_ids'])
        self.assertEqual([m['bar_type'] for m in b['markets']],c['bar_types'])
        self.assertEqual(sum(v['starting_balance'] for v in b['venues'].values()),c['initial_capital'])
        self.assertTrue(all(v['starting_balance']==c['initial_capital']/2 for v in b['venues'].values()))
        self.assertTrue(all(v['default_leverage']==c['leverage'] for v in b['venues'].values()))

    def test_no_single_venue_support_or_native_admission_claim(self):
        self.assertEqual(self.manifest['venue_support'],{'benchmark_venue':None,'deployable_venues':[]})
        self.assertEqual(self.manifest['distribution'],'none')
        self.assertTrue(self.manifest['benchmark']['run_id'])
        self.assertEqual(self.manifest['v2_admission']['consumption_status'], 'research_only')
        self.assertTrue(all(check['result'] == 'pending' for check in self.manifest['v2_admission']['checks'].values()))
        validate_candidate(PACKAGE.name,PACKAGE)

    def test_each_parameter_uses_single_preset_source(self):
        definitions={d['name']:d for d in self.manifest['parameter_definitions']}
        self.assertEqual(set(definitions),set(self.preset['strategy']))
        self.assertFalse(definitions['max_total_exposure_fraction']['editable'])

    def test_capital_sizing_requires_actual_equity_and_exposure(self):
        tree=ast.parse((PACKAGE/'strategy.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision']
        self.assertEqual(len(calls),1)
        args={n.arg:n.value for n in calls[0].keywords}
        for key in ('current_equity','current_gross_exposure','reserved_open_order_exposure'):
            self.assertEqual(ast.unparse(args[key]),'snapshot.'+key)
