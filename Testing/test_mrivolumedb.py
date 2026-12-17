"""Tests of NeuroPETLib.mrivolumedb (FastSurfer MRI volume database; numpy only, no Slicer)."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "NeuroPET"))

from NeuroPETLib import mrivolumedb as mdb  # noqa: E402


def _volumes(age, etiv, rng, noise=0.05):
    hippo = 4.0 - 0.02 * (age - 50) + 0.002 * (etiv - 1500) + rng.normal(0, noise)
    return {"Hippocampus L": hippo, "Hippocampus R": hippo * 1.02, "Hippocampus": hippo * 2.02,
            "Lateral ventricle L": 8 + 0.2 * (age - 50), "Lateral ventricle R": 8 + 0.2 * (age - 50),
            "3rd ventricle": 1.0, "CSF": 1.2, "Cerebral white matter L": 230.0, "Cerebral white matter R": 231.0,
            "Superior frontal L": 22.0, "Superior frontal R": 21.0, "Cerebellum whole": 120.0}


class MriVolumeDbTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def _db(self, n=40, datasets=("a", "b"), shift=0.0):
        folder, header = mdb.createDatabase(self.root, "Test MRI", templateMl=1400.0, space="MNI")
        rng = np.random.default_rng(1)
        for i in range(n):
            sex = "M" if i % 2 else "F"
            age = 20 + (i * 1.7) % 65
            etiv = 1300 + (i * 37) % 400
            dataset = datasets[(i // 2) % len(datasets)]
            volumes = _volumes(age, etiv, rng)
            if dataset == "b" and shift:
                volumes = {k: v + shift for k, v in volumes.items()}
            mdb.addSubject(folder, {"id": f"s{i:02d}", "age": age, "sex": sex, "dataset": dataset,
                                    "etivMl": etiv, "etivDet": 1.0}, volumes)
        return folder

    def test_create_and_list(self):
        folder, header = mdb.createDatabase(self.root, "My DB")
        self.assertEqual(header["kind"], mdb.KIND)
        self.assertEqual([f for f, _ in mdb.databases(self.root)], [folder])
        self.assertFalse(os.path.isfile(os.path.join(folder, "database.json")))   # PET lists never see it
        with self.assertRaises(ValueError):
            mdb.createDatabase(self.root, "My DB")

    def test_add_needs_sex_and_age(self):
        folder, _ = mdb.createDatabase(self.root, "X")
        with self.assertRaises(ValueError):
            mdb.addSubject(folder, {"id": "a", "age": 50, "sex": "", "etivMl": 1500}, {"Hippocampus L": 4})
        with self.assertRaises(ValueError):
            mdb.addSubject(folder, {"id": "a", "age": "", "sex": "F", "etivMl": 1500}, {"Hippocampus L": 4})
        row = mdb.addSubject(folder, {"id": "a", "age": 50, "sex": "female", "etivMl": 1500}, {"Hippocampus L": 4})
        self.assertEqual(row["sex"], "F")
        with self.assertRaises(ValueError):
            mdb.addSubject(folder, {"id": "a", "age": 50, "sex": "F", "etivMl": 1500}, {"Hippocampus L": 4})
        mdb.addSubject(folder, {"id": "a", "age": 51, "sex": "F", "etivMl": 1500}, {"Hippocampus L": 4}, replace=True)
        self.assertEqual(mdb.subjectCount(folder), 1)

    def test_derived_totals(self):
        v = mdb.withDerived(_volumes(50, 1500, np.random.default_rng(0), noise=0))
        self.assertAlmostEqual(v[mdb.TOTAL_VENTRICLES], 8 + 8 + 1.0)
        # brain: hippocampi, white matter, superior frontal (no ventricles, CSF, merged or group rows)
        self.assertAlmostEqual(v[mdb.TOTAL_BRAIN], 4.0 + 4.08 + 230 + 231 + 22 + 21)
        self.assertAlmostEqual(v[mdb.TOTAL_CORTEX], 43.0)

    def test_etiv(self):
        self.assertAlmostEqual(mdb.etivFromDet(1.1, 1400.0), 1400.0 / 1.1)
        with self.assertRaises(ValueError):
            mdb.etivFromDet(-1.0, 1400.0)
        self.assertAlmostEqual(mdb.maskVolumeMl(np.ones((10, 10, 10)), np.diag([2.0, 2.0, 2.0, 1.0])), 8.0)

    def test_model_recovers_coefficients(self):
        folder = self._db(n=200)
        model = mdb.computeModel(folder)
        for sex in ("M", "F"):
            region = model["sexes"][sex]["regions"]["Hippocampus L"]
            self.assertAlmostEqual(region["coef"][1], -0.02, delta=0.003)
            self.assertAlmostEqual(region["coef"][2], 0.002, delta=0.0005)
            self.assertAlmostEqual(region["sd"], 0.05, delta=0.015)
        for name in (mdb.MODEL_CSV, mdb.COMPARISON_CSV, mdb.DATASET_CSV):
            self.assertTrue(os.path.isfile(os.path.join(folder, mdb.STATS_DIR, name)))
        self.assertFalse(mdb.readHeader(folder)["statistics"]["stale"])
        mdb.addSubject(folder, {"id": "new", "age": 50, "sex": "F", "etivMl": 1500},
                       _volumes(50, 1500, np.random.default_rng(3)))
        self.assertTrue(mdb.readHeader(folder)["statistics"]["stale"])

    def test_score_prediction_interval(self):
        folder = self._db(n=200)
        model = mdb.computeModel(folder)
        normal = mdb.score(model, "M", "Hippocampus L", 4.0, 50, 1500)
        self.assertLess(abs(normal["z"]), 0.5)
        self.assertAlmostEqual(normal["percentile"], 50.0, delta=20.0)
        low = mdb.score(model, "M", "Hippocampus L", 4.0 - 0.2, 50, 1500)
        self.assertLess(low["z"], -2.5)
        # the prediction SD grows away from the normals' mean age / eTIV
        far = mdb.score(model, "M", "Hippocampus L", 4.0, 100, 2200)
        self.assertGreater(far["sd"], normal["sd"])
        self.assertIsNone(mdb.score(model, "M", "Nothing", 1, 50, 1500))
        rows, notes = mdb.compareSubject(model, _volumes(95, 1500, np.random.default_rng(0)), 95, "male", 1500)
        self.assertTrue(rows)
        self.assertTrue(any("outside" in n for n in notes))
        rows, notes = mdb.compareSubject(model, {}, 50, "", 1500)
        self.assertFalse(rows)

    def test_too_few_of_a_sex(self):
        folder = self._db(n=12)
        model = mdb.computeModel(folder, minSubjects=10)
        self.assertEqual(model["sexes"], {})
        self.assertEqual(len(model["notes"]), 2)

    def test_dataset_effect(self):
        folder = self._db(n=200, shift=0.15)
        mdb.computeModel(folder)
        import csv
        with open(os.path.join(folder, mdb.STATS_DIR, mdb.DATASET_CSV)) as f:
            rows = [r for r in csv.DictReader(f) if r["region"] == "Hippocampus L" and r["sex"] == "M"]
        effects = {r["dataset"]: float(r["meanZ"]) for r in rows}
        self.assertGreater(effects["b"] - effects["a"], 1.0)

    def test_t_cdf(self):
        self.assertAlmostEqual(mdb._tCdf(0.0, 50), 0.5)
        self.assertAlmostEqual(mdb._tCdf(-1.645, 10000), 0.05, delta=0.002)
        self.assertTrue(math.isfinite(mdb._tCdf(-3.0, 5)))


if __name__ == "__main__":
    unittest.main()
