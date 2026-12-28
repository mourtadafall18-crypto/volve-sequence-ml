"""Tests minimaux du bloc A.   Lancer depuis la racine :  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bloca import database, qc, sequence, volve_picks  # noqa: E402


class TestBase(unittest.TestCase):
    def test_mnemoniques(self):
        for brut, attendu in [("RD", "RDEP"), ("DT", "DTC"), ("LFP_RHOB", "RHOB"), ("gr", "GR")]:
            self.assertEqual(database.canonical(brut), attendu)
        self.assertIsNone(database.canonical("PHIF"))

    def test_aller_retour_sqlite(self):
        df = pd.DataFrame({"GR": [10.0, np.nan, 30.0], "RHOB": [2.2, 2.3, 2.4]},
                          index=pd.Index([1.0, 1.5, 2.0], name="DEPTH"))
        with tempfile.TemporaryDirectory() as d:
            con = database.connect(Path(d) / "t.db")
            database.insert_well_frame(con, "P1", df)
            lu = database.read_well(con, "P1", ["GR", "RHOB"])
            con.close()
        np.testing.assert_allclose(lu["RHOB"].values, df["RHOB"].values)
        self.assertTrue(np.isnan(lu.loc[1.5, "GR"]))


class TestQC(unittest.TestCase):
    def test_nulls_et_bornes(self):
        out = qc.clean(pd.DataFrame({"GR": [-999.25, 50.0, 1000.0], "RHOB": [2.3, -999.25, 5.0]}))
        self.assertEqual(int(out["GR"].notna().sum()), 1)
        self.assertEqual(int(out["RHOB"].notna().sum()), 1)

    def test_normalisation_du_puits_de_reference(self):
        d = pd.DataFrame({"GR": np.linspace(20, 120, 200)})
        out = qc.normalize_gr({"A": d, "B": d * 2}, "A")
        np.testing.assert_allclose(out["A"]["GR_N"], d["GR"])
        np.testing.assert_allclose(out["B"]["GR_N"], d["GR"])


class TestSequence(unittest.TestCase):
    def test_correspondance_des_surfaces(self):
        auto = pd.DataFrame({"depth": [100.0, 150.0, 300.0], "kind": ["MFS", "SB", "TS"]})
        man = pd.DataFrame({"depth": [102.0, 151.0], "kind": ["MFS", "SB"]})
        r = sequence.match_surfaces(auto, man, tol_m=3)
        self.assertEqual(r["matched"], 2)
        self.assertAlmostEqual(r["recall"], 1.0)
        self.assertAlmostEqual(r["precision"], 2 / 3)

    def test_une_surface_auto_ne_sert_qu_une_fois(self):
        auto = pd.DataFrame({"depth": [100.0], "kind": ["MFS"]})
        man = pd.DataFrame({"depth": [99.0, 101.0], "kind": ["MFS", "MFS"]})
        self.assertEqual(sequence.match_surfaces(auto, man, tol_m=3)["matched"], 1)

    def test_raffinement_fusionne_les_surfaces_proches(self):
        s = pd.DataFrame({"depth": [100.0, 102.0, 160.0], "kind": ["MFS", "TS", "SB"],
                          "confidence": [0.9, 0.5, 0.8]})
        r = sequence.refine_surfaces(s, min_gap_m=5, min_conf=0.25, enforce_cycle=False)
        self.assertEqual(r["depth"].tolist(), [100.0, 160.0])

    def test_pic_de_gr_donne_une_mfs(self):
        z = np.arange(0, 100, 0.5)
        gr = pd.Series(40 + 100 * np.exp(-((z - 50) / 3) ** 2), index=z)
        mfs = sequence.mfs_candidates(gr)
        self.assertEqual(len(mfs), 1)
        self.assertLess(abs(mfs["depth"].iloc[0] - 50), 1.5)


class TestSommets(unittest.TestCase):
    def test_noms_de_puits(self):
        m = volve_picks.match_wells(pd.Series(["NO 15/9-F-1 B", "NO 15/9-19 BT2", "NO 15/5-7 A"]),
                                    ["15/9-F-1B", "15/9-19B&BT2"])
        self.assertEqual(m.tolist()[:2], ["15/9-F-1B", "15/9-19B&BT2"])
        self.assertTrue(pd.isna(m.iloc[2]))

    def test_tvd_sans_extrapolation(self):
        pts = pd.DataFrame({"md": [100.0, 200.0], "tvdss": [-80.0, -160.0]})
        r = volve_picks.tvd_from_points(np.array([50.0, 150.0]), pts)
        self.assertTrue(np.isnan(r[0]))
        self.assertAlmostEqual(r[1], -120.0)


if __name__ == "__main__":
    unittest.main()
