import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thickness_export import (
    attach_regional_fcl,
    attach_thickness,
    export_thickness_surfaces,
)


class Tests(unittest.TestCase):
    def item(self):
        v = np.array([[1, 1, 1], [2, 1, 1], [1, 2, 1], [2, 2, 1], [1, 1, 2]], float)
        f = np.array([[0, 1, 2], [1, 2, 3], [0, 1, 4]])
        item = dict(vertices_sub=v, faces=f, coverage_class=np.array([1, 2, 0], np.uint8))
        mesh = SimpleNamespace(vertices_sub=v, faces=f[:2])
        return item, mesh

    def test_values(self):
        item, m = self.item()
        attach_thickness(item, [(m, np.array([1, 2, 3, 4, 5]), np.ones(5, bool))])
        np.testing.assert_equal(item["thickness_mm"], [2, 0, -1])
        np.testing.assert_equal(item["thickness_valid"], [1, 1, 0])

    def test_unmatched_not_zero(self):
        item, m = self.item()
        attach_thickness(item, [(m, np.ones(5), np.array([False, True, True, True, True]))])
        self.assertEqual(item["thickness_mm"][0], -1)
        self.assertEqual(item["thickness_valid"][0], 0)

    def test_conflict(self):
        item, m = self.item()
        with self.assertRaises(ValueError):
            attach_thickness(
                item,
                [(m, np.ones(5), np.ones(5, bool)), (m, np.ones(5) * 2, np.ones(5, bool))],
            )

    def test_regional_fcl(self):
        item, m = self.item()
        roi_names = ["aMFC", "ccMFC"]
        masks = {
            1: np.array([True, True, False, False, False]),
            2: np.array([False, False, True, True, False]),
        }
        # Face 0: verts (0,1,2) -> ROI 1 has 2 verts, ROI 2 has 1 vert => ROI 1
        # Face 1: verts (1,2,3) -> ROI 2 has 2 verts, ROI 1 has 1 vert => ROI 2
        # Face 2: outside coverage_class != 0 => ROI 0 (unassigned)
        attach_regional_fcl(item, [(m, masks)], np.array([12.5, 40.0]), roi_names)
        np.testing.assert_array_equal(item["roi_id"], [1, 2, 0])
        np.testing.assert_allclose(item["fcl_percent"], [12.5, 40.0, -1.0])
        np.testing.assert_array_equal(item["fcl_valid"], [1, 1, 0])
        np.testing.assert_array_equal(item["roi_candidate_count"], [2, 2, 0])
        self.assertEqual(item["regional_fcl"]["1"], {"name": "aMFC", "fcl_percent": 12.5})
        self.assertEqual(item["regional_fcl"]["2"], {"name": "ccMFC", "fcl_percent": 40.0})

    def test_vtp(self):
        item, m = self.item()
        attach_thickness(item, [(m, np.array([1, 2, 3, 4, 5]), np.ones(5, bool))])
        roi_names = ["aMFC", "ccMFC"]
        masks = {
            1: np.array([True, True, True, False, False]),
            2: np.array([False, False, False, True, False]),
        }
        attach_regional_fcl(item, [(m, masks)], np.array([10.0, 25.0]), roi_names)
        a = np.diag([0.7, 0.4, 0.4, 1.0])
        a[:3, 3] = [10, 20, 30]
        with tempfile.TemporaryDirectory() as d:
            manifest = export_thickness_surfaces(d, dict(femur=item, tibia=item), a, "right")
            self.assertEqual(manifest["shared_data_range_mm"], [0, 2])
            self.assertEqual(manifest["regional_fcl"]["1"]["name"], "aMFC")
            root = ET.parse(Path(d) / "femur_thickness.vtp")
            self.assertEqual(root.find('.//CellData/DataArray[@Name="thickness_mm"]').text, "2 0 -1")
            self.assertEqual(root.find('.//CellData/DataArray[@Name="roi_id"]').text, "1 1 0")
            coords = np.fromstring(root.find(".//Points/DataArray").text, sep=" ").reshape(-1, 3)
            np.testing.assert_allclose(coords[0], [10, 20, 30])
            try:
                from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
            except ImportError:
                return
            reader = vtkXMLPolyDataReader()
            reader.SetFileName(str(Path(d) / "femur_thickness.vtp"))
            reader.Update()
            self.assertEqual(reader.GetOutput().GetNumberOfCells(), 3)
            self.assertEqual(reader.GetOutput().GetCellData().GetArray("thickness_mm").GetValue(0), 2)


if __name__ == "__main__":
    unittest.main()
