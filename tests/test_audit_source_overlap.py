import unittest

from data_pipeline.audit_source_overlap import compare, canonical_formula, spacegroup_number


def smidt(pid='mp-1', parent='mp-2', formula='BaTiO3', sg=99):
    return dict(id='s', project='ferroelectrics', identifier='wfid_s', formula=formula,
                data=dict(polar=dict(mpid=pid, spacegroup={'value':sg}),
                          nonpolar=dict(mpid=parent), workflow=dict(category='smooth')))


def ricci(cid, pid, formula, sg):
    return dict(id=cid, project='ferroelectrics_ext', identifier=pid, formula=formula,
                data=dict(Polar=dict(spacegroup=sg)))


class SourceOverlapTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(canonical_formula('BaTiO3'), canonical_formula('Ti2Ba2O6'))
        self.assertEqual(canonical_formula('Ca3(PO4)2'), canonical_formula('Ca3P2O8'))
        self.assertEqual(spacegroup_number('P4mm'), 99)
        self.assertEqual(spacegroup_number('Pna2_1'), 33)
        self.assertEqual(spacegroup_number('R3cH'), 161)

    def test_overlap_policy(self):
        manifest = [dict(source='smidt', seed_id='seed', polar_mpid='mp-100',
                         historical_polar_ids=['mp-1'], parent_id='mp-200',
                         historical_parent_ids=['mp-2']),
                    dict(source='ricci', seed_id='ricci_alias', polar_mpid='mp-1000',
                         historical_polar_ids=['mp-100'])]
        records = [
            ricci('exact','mp-1','BaTiO3','P4mm'),
            ricci('alias','mp-1000','BaTiO3','P4mm'),
            ricci('parent','mp-200','BaTiO3','P4mm'),
            ricci('same','mp-3','Ti2Ba2O6','P4mm'),
            ricci('polymorph','mp-4','BaTiO3','R3m'),
            ricci('clear','mp-5','KNbO3','P4mm'),
            ricci('bad','mp-6','KNbO3','not-a-group'),
        ]
        report = compare([smidt()], records, manifest)
        out = {r['contribution_id']:r for r in report['ricci_records']}
        self.assertEqual(out['exact']['status'], 'hold_id_overlap')
        self.assertIn('historical_or_updated_polar_alias',out['alias']['reasons'])
        self.assertIn('historical_or_updated_parent_alias',out['parent']['reasons'])
        self.assertEqual(out['same']['status'], 'hold_composition_and_sg')
        self.assertEqual(out['polymorph']['status'], 'hold_composition_only')
        self.assertEqual(out['clear']['status'], 'metadata_screen_clear')
        self.assertEqual(out['bad']['status'], 'hold_metadata_error')
        self.assertEqual(len(report['alias_ledger']),3)

    def test_duplicate_conflicts(self):
        r = ricci('r','mp-7','KNbO3','P4mm')
        report = compare([smidt(),smidt()],[r,r],[])
        self.assertEqual(report['summary']['ricci_records'],1)
        with self.assertRaisesRegex(ValueError,'Conflicting duplicate'):
            compare([smidt(),smidt(pid='mp-8')],[r],[])


if __name__ == '__main__':
    unittest.main()
