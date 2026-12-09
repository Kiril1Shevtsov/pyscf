"""Compare frozen-orbital molecular GKS Casida and full RPA spectra."""

import unittest

import numpy
from numpy.testing import assert_allclose

from pyscf import dft, gto, lib, tdscf


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
        cls.mf = dft.GKS(mol)
        cls.mf.xc = "LDA,VWN"
        cls.mf.grids.level = 2
        cls.mf.conv_tol = 1e-12
        with lib.with_omp_threads(1):
            cls.mf.kernel()
        if not cls.mf.converged:
            raise RuntimeError("LiH GKS reference did not converge")

    def check_full_rpa(self, frozen):
        with lib.with_omp_threads(1):
            casida = tdscf.gks.CasidaTDDFT(self.mf, frozen=frozen)
            vind, hdiag = casida.gen_vind()
            omega = vind(numpy.eye(len(hdiag))).T
            actual = numpy.sqrt(numpy.linalg.eigvalsh(omega))

            # The full RPA formulation uses the same active space and
            # evaluates the XC kernel at the full ground-state density.
            rpa = tdscf.gks.TDDFT(self.mf, frozen=frozen)
            vind, hdiag = rpa.gen_vind()
            eigenvalues = numpy.linalg.eigvals(vind(numpy.eye(len(hdiag))).T)
        assert_allclose(eigenvalues.imag, 0., atol=1e-9)
        expected = numpy.sort(eigenvalues.real[eigenvalues.real > 1e-9])
        assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)

    def test_frozen_occupied(self):
        self.check_full_rpa(1)

    def test_frozen_virtual(self):
        self.check_full_rpa([-1])

    def test_no_frozen_orbitals(self):
        self.check_full_rpa(None)


if __name__ == "__main__":
    unittest.main()
