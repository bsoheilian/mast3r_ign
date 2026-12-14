import os
import unittest
from unittest.mock import patch

from mast3r.utils import host_path


class HostPathTests(unittest.TestCase):
    def setUp(self):
        host_path._VOLUME_MAP = None

    def tearDown(self):
        host_path._VOLUME_MAP = None

    def test_specific_mount_and_prefix_boundaries(self):
        mapping = "/mast3r_ign=/host/repo\n/mast3r_ign/data=/other/data"
        with patch.dict(os.environ, {"HOST_PATH_MAP": mapping}):
            self.assertEqual(
                host_path.container_to_host("/mast3r_ign/data/scene/file"),
                "/other/data/scene/file",
            )
            self.assertEqual(
                host_path.container_to_host("/mast3r_ign/database/file"),
                "/host/repo/database/file",
            )
            self.assertEqual(host_path.container_to_host("/unmounted"), "/unmounted")

    def test_host_path_can_contain_equals(self):
        with patch.dict(os.environ, {"HOST_PATH_MAP": "/dchan=/host/a=b"}):
            self.assertEqual(host_path.container_to_host("/dchan/file"), "/host/a=b/file")

    def test_invalid_mapping_is_reported(self):
        with patch.dict(os.environ, {"HOST_PATH_MAP": "/container=relative"}):
            with self.assertRaisesRegex(ValueError, "Invalid HOST_PATH_MAP"):
                host_path.container_to_host("/container/file")

    def test_no_mapping_preserves_input(self):
        with patch.dict(os.environ, {"HOST_PATH_MAP": ""}):
            self.assertEqual(host_path.container_to_host("relative/path"), "relative/path")


if __name__ == "__main__":
    unittest.main()
