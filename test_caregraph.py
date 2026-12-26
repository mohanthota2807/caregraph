import unittest
from app import Scenario, simulate, detail, rescore, Edit, stays
from db import DATA


class Planning(unittest.TestCase):
    def test_limits(self):
        for extra in [0, 10, 60]:
            for cap in [1, 20, 100]:
                s = Scenario(arrivals=extra, capacity=[cap] * 6)
                f = {k: [0.1] * 4 + [0.75] * 4 for k in ["low", "high", "risk"]}
                for r in simulate(s, [f] * 20)["results"]:
                    z = r["best"]
                    self.assertLessEqual(z["cost"], r["before"]["cost"])
                    for covered, limit, need, gap in zip(
                        z["covered"], z["limit"], z["need"], z["gaps"]
                    ):
                        self.assertTrue(0 <= covered <= limit)
                        self.assertEqual(covered + gap, need)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            Scenario(arrivals=-1)
        with self.assertRaises(ValueError):
            Edit(oxygen=101)

    @unittest.skipUnless((DATA / "metrics.json").exists(), "requires trained database")
    def test_replay(self):
        k = stays()[0]["id"]
        frame = detail(k)["frames"][0]
        r = rescore(k, frame["hour"], Edit())
        for a, b in zip(r["risk"], frame["risk"]):
            self.assertAlmostEqual(a, b, places=4)
        rescore(k, frame["hour"], Edit(oxygen=90))
        self.assertEqual(detail(k)["frames"][0], frame)


if __name__ == "__main__":
    unittest.main()
