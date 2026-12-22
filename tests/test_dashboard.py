import unittest
import dashboard as app


class DashboardTest(unittest.TestCase):
    def test_layout(self):
        client = app.server.test_client()
        for path in ("/", "/_dash-layout", "/_dash-dependencies"):
            self.assertEqual(client.get(path).status_code, 200)

    def test_snapshots(self):
        self.assertEqual(len(app.df_full), 1000)
        for slot in range(10):
            result = app.update_dashboard(slot, app.categories)
            self.assertEqual(len(result[-1]), 100)
            self.assertEqual(len(result[0].data[-1].lat), 100)

    def test_construction(self):
        result = app.update_dashboard(2, ["Construction"])
        self.assertEqual(round(result[7].data[0].value, 1), 68.2)
        self.assertEqual({r["Noise Category"] for r in result[-1]}, {"Construction"})
        self.assertEqual(len(result[1].data[0].x), 10)

    def test_clear(self):
        for selection in ([], None):
            result = app.update_dashboard(0, selection)
            self.assertEqual(result[-1], [])
            self.assertFalse(result[7].data)
