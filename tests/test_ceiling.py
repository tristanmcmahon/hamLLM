"""The test process has an outer memory ceiling that does not depend on the sandbox code under test."""
import resource
import unittest

from tests import _ceiling


class Ceiling(unittest.TestCase):
    def test_the_test_process_has_a_finite_address_space_ceiling(self):
        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        if _ceiling.CEILING <= 0:
            self.skipTest("HAMLLM_TEST_AS_BYTES=0 disables the ceiling")
        self.assertNotEqual(soft, resource.RLIM_INFINITY)
        self.assertLessEqual(soft, _ceiling.CEILING)

    def test_a_runaway_allocation_fails_instead_of_growing(self):
        if _ceiling.CEILING <= 0:
            self.skipTest("HAMLLM_TEST_AS_BYTES=0 disables the ceiling")
        with self.assertRaises(MemoryError):
            bytearray(_ceiling.CEILING + (1 << 30))  # never touched: fails at reservation, uses no real memory
