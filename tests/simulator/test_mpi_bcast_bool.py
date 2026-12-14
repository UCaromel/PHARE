import unittest

from pyphare import cpp
from pyphare.simulator.simulator import startMPI


class MpiBcastBoolTest(unittest.TestCase):
    def setUp(self):
        startMPI()

    def test_every_rank_gets_the_value_of_rank_0(self):
        for value_on_rank_0 in (True, False):
            local = value_on_rank_0 if cpp.mpi_rank() == 0 else not value_on_rank_0
            self.assertEqual(cpp.mpi_bcast_bool(local), value_on_rank_0)

    def test_every_rank_gets_the_value_of_the_given_root(self):
        root = cpp.mpi_size() - 1
        for value_on_root in (True, False):
            local = value_on_root if cpp.mpi_rank() == root else not value_on_root
            self.assertEqual(cpp.mpi_bcast_bool(local, root), value_on_root)


if __name__ == "__main__":
    unittest.main()
