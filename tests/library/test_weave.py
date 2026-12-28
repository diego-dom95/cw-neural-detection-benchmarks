import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("weave", ROOT / "examples/weave.py")
weave = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(weave)


class WeaveTests(unittest.TestCase):
    def test_segments_and_mismatch(self):
        config = SimpleNamespace(start_time=1200300463, duration=403200, reference_frequency=500,
                                 source_bandwidth=.05, minimum_spindown=-1e-10, maximum_spindown=0,
                                 sqrt_sx=1e-23)
        for segments in (1, 4):
            setup = weave.setup_command(config, segments, Path("ephem"))
            self.assertIn(f"--first-segment=1200300463/{403200 / segments}", setup)
            self.assertIn("--ref-time=1200502063.0", setup)
            command = weave.search_command("*.sft", config, segments, .2, 17, "ResampCUDA")
            self.assertIn("--f1dot=-1e-10,0", command)
            self.assertIn("--freq=500,500.05", command)
            self.assertIn("--sky-patch-index=17", command)
            self.assertIn("--sky-patch-count=1024", command)
            self.assertIn("--semi-max-mismatch=0.2", command)
            self.assertEqual("--coh-max-mismatch=0.2" in command, segments == 4)
            self.assertIn("--interpolation=" + ("TRUE" if segments == 4 else "FALSE"), command)

    def test_schedule(self):
        self.assertEqual(weave.observing_mask("complete").sum(1).tolist(), [224, 224])
        self.assertEqual(weave.observing_mask("gapped").sum(1).tolist(), [145, 145])
