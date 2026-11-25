import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from package_handoff import package
from verify_handoff import verify


class HandoffTests(unittest.TestCase):
    def fixture(self, root):
        policy = json.loads(Path("distribution.json").read_text())
        policy["rootFiles"] = ["README.md", "distribution.json"]
        policy["directories"] = ["web"]
        (root / "distribution.json").write_text(json.dumps(policy))
        (root / "README.md").write_text("Example source\n")
        (root / "web").mkdir(); (root / "web/index.html").write_text("<h1>Example</h1>")
        (root / ".aws").mkdir(); (root / ".aws/credentials").write_text("sentinel, never exported")
        (root / ".env").write_text("sentinel, never exported")
        return root

    def test_export_roundtrip_omits_private_state_and_checks_hashes(self):
        with tempfile.TemporaryDirectory(prefix="grounded-package-test-") as folder:
            root = self.fixture(Path(folder))
            output = root / "releases/bundle.zip"
            result = package(root, output)
            self.assertTrue(verify(output)["verified"])
            with zipfile.ZipFile(output) as archive:
                self.assertFalse(any(".aws" in name or ".env" in name for name in archive.namelist()))
                self.assertIn("grounded/web/index.html", archive.namelist())
            self.assertEqual(len(result["sha256"]), 64)
            first_hash = result["sha256"]
            self.assertEqual(package(root, output)["sha256"], first_hash)

    def test_private_file_in_included_tree_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="grounded-package-test-") as folder:
            root = self.fixture(Path(folder)); (root / "web/.env").write_text("must reject")
            with self.assertRaisesRegex(ValueError, "Private-looking"):
                package(root)

    def test_unlisted_archive_member_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="grounded-package-test-") as folder:
            root = self.fixture(Path(folder)); output = root / "releases/bundle.zip"; package(root, output)
            with zipfile.ZipFile(output, "a") as archive:
                archive.writestr("grounded/.aws/credentials", "must reject")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify(output)


if __name__ == "__main__":
    unittest.main()
