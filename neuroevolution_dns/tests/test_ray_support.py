import unittest
from types import SimpleNamespace

from neuroevolution_dns.ray_support import is_ray_memory_error


class RayMemoryErrorTests(unittest.TestCase):
    def test_detects_ray_oom_and_memory_pressure_messages(self):
        class FakeOutOfMemoryError(Exception):
            pass

        class FakeRayError(Exception):
            pass

        ray = SimpleNamespace(
            exceptions=SimpleNamespace(OutOfMemoryError=FakeOutOfMemoryError)
        )

        self.assertTrue(is_ray_memory_error(FakeOutOfMemoryError(), ray))
        self.assertTrue(is_ray_memory_error(FakeRayError("OOM kill"), ray))
        self.assertTrue(is_ray_memory_error(FakeRayError("node low on memory"), ray))
        self.assertFalse(is_ray_memory_error(FakeRayError("actor exited"), ray))


if __name__ == "__main__":
    unittest.main()
