"""Keep lightweight graph modules importable without OCR/native PDF imports."""

import subprocess
import sys
import unittest


class TestGraphRAGPackageImport(unittest.TestCase):
    def test_package_import_does_not_load_pipeline_or_paddle(self):
        code = (
            "import sys; import mx_rag.graphrag; "
            "assert 'mx_rag.graphrag.graphrag_pipeline' not in sys.modules; "
            "assert 'mx_rag.document.loader.pdf_loader' not in sys.modules; "
            "assert 'paddle' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
