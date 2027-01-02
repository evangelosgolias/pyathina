"""Stage 4 of complex data: the Igor console. FFT (complex output), IFFT,
WaveStats /C, MatrixOp's complex results, ModifyImage imCmplxMode and
ModifyGraph cmplxMode. Expected values come from the definitions in
Igor's manual, worked out here by direct sums (no FFT), from its
documented example, and from Igor Pro 9.05 itself (IgorReferenceTests: the
same commands run there on 8 December 2026). Igor's transform is

    F[n] = Σ f[k] exp(+2πi kn/N),    f[k] = (1/N) Σ F[n] exp(−2πi kn/N).
"""

from __future__ import annotations

import math
import os
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina import complex_data, igor_fourier
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase


def dft(values, axes) -> np.ndarray:
    """Igor's forward transform by its definition, Σ f[k] exp(+2πi kn/N)
    along each of ``axes`` (matrix products, no FFT)."""
    result = np.asarray(values, dtype=np.complex128)
    for axis in axes:
        count = result.shape[axis]
        k = np.arange(count)
        matrix = np.exp(2j * np.pi * np.outer(k, k) / count)
        moved = np.tensordot(matrix, np.moveaxis(result, axis, 0), axes=(1, 0))
        result = np.moveaxis(moved, 0, axis)
    return result


class _Console(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.session = PyAthinaSession(self.experiment)
        self.console = WaveConsole(self.session, mode="igor")

    def run_lines(self, *lines: str) -> str:
        stream = StringIO()
        with redirect_stdout(stream):
            for line in lines:
                self.console.push(line)
        return stream.getvalue()

    def item(self, name: str):
        return next(item for item in self.experiment.items() if item.name == name)

    def igor(self, name: str) -> np.ndarray:
        """Values in Igor's order: [row][column][layer][chunk]."""
        item = self.item(name)
        if item.profile is not None:
            return np.asarray(item.profile.values)
        values = np.asarray(item.full_stack.data)
        if values.ndim == 4:
            return values.transpose(3, 2, 1, 0)
        if values.shape[0] == 1:
            return values[0].T
        return values.transpose(2, 1, 0)

    def x(self, name: str) -> tuple[np.ndarray, str]:
        """The rows' scaled values and units."""
        item = self.item(name)
        data = item.profile if item.profile is not None else item.full_stack.data_array
        coord = data.coords["x"]
        return np.asarray(coord.values), str(coord.attrs.get("units", ""))

    def y(self, name: str) -> tuple[np.ndarray, str]:
        coord = self.item(name).full_stack.data_array.coords["y"]
        return np.asarray(coord.values), str(coord.attrs.get("units", ""))

    def ok(self, *lines: str) -> None:
        self.assertEqual(self.run_lines(*lines), "")


class FFTTests(_Console):
    def test_igors_documented_example(self) -> None:
        # The manual's "FFT Amplitude Scaling": DC 128 (1 after dividing by
        # N), the 125 Hz peak -64 (-1 after doubling and dividing by N).
        self.ok(
            "Make/N=128 wave0",
            'SetScale/P x 0,1e-3,"s",wave0',
            "wave0= 1 - cos(2*Pi*125*x)",
            "FFT wave0",  # no flags: the wave itself is transformed
        )
        spectrum = self.igor("wave0")
        self.assertEqual(spectrum.dtype, np.complex64)  # single precision in
        self.assertEqual(spectrum.size, 65)
        x, units = self.x("wave0")
        np.testing.assert_allclose(x, 7.8125 * np.arange(65))  # 1/(N·dx), from 0
        self.assertEqual(units, "Hz")
        self.assertAlmostEqual(complex(spectrum[0]), 128.0, places=3)
        self.assertAlmostEqual(complex(spectrum[16]), -64.0, places=3)  # 125 Hz
        others = np.delete(np.abs(spectrum), [0, 16])
        self.assertLess(others.max(), 1e-3)
        # IFFT gives the wave back: 128 real points, dx = 1 ms, in s.
        self.ok("IFFT wave0")
        back = self.igor("wave0")
        self.assertEqual(back.dtype, np.float32)
        np.testing.assert_allclose(back, 1 - np.cos(2 * np.pi * 125 * 1e-3 * np.arange(128)), atol=1e-5)
        x, units = self.x("wave0")
        np.testing.assert_allclose(x, 1e-3 * np.arange(128), rtol=1e-12)
        self.assertEqual(units, "s")

    def test_real_wave_follows_the_definition(self) -> None:
        self.ok(
            "Make/D/N=16 w = cos(2*pi*3*p/16) + 0.5*sin(2*pi*5*p/16) + 0.25 + 0.01*p^2",
            "FFT/DEST=spec w",
        )
        signal = np.cos(2 * np.pi * 3 * np.arange(16) / 16) + 0.5 * np.sin(2 * np.pi * 5 * np.arange(16) / 16)
        signal += 0.25 + 0.01 * np.arange(16) ** 2
        spectrum = self.igor("spec")
        self.assertEqual(spectrum.dtype, np.complex128)
        np.testing.assert_allclose(spectrum, dft(signal, (0,))[:9], atol=1e-12)
        np.testing.assert_allclose(self.igor("w"), signal)  # /DEST keeps the source

    def test_the_sign_of_i(self) -> None:
        # sin(2π·3k/N) gives +iN/2 at n = 3 with exp(+2πi kn/N): phase +π/2
        # (numpy's convention would give −π/2).
        self.ok("Make/D/N=32 sn = sin(2*pi*3*p/32)", "FFT/OUT=5/DEST=ph sn", "FFT/DEST=c sn")
        self.assertAlmostEqual(complex(self.igor("c")[3]), 16j, places=10)
        self.assertAlmostEqual(float(self.igor("ph")[3]), math.pi / 2, places=10)

    def test_output_modes(self) -> None:
        self.ok("Make/D/N=12 w = exp(-((p-4)/2)^2) + 0.3*cos(p)")
        values = self.igor("w").copy()
        spectrum = dft(values, (0,))[:7]
        power = np.abs(spectrum) ** 2
        scaled = power * np.r_[1.0, np.full(5, 2.0), 1.0]  # 2× but DC and Nyquist
        for flags, expected in (
            ("/OUT=2", spectrum.real), ("/REAL", spectrum.real),
            ("/OUT=3", np.abs(spectrum)), ("/MAG", np.abs(spectrum)),
            ("/OUT=4", power), ("/MAGS", power),
            ("/OUT=5", np.angle(spectrum)),
            ("/OUT=6", np.sqrt(scaled)), ("/OUT=7", scaled),
        ):
            with self.subTest(flags=flags):
                self.ok(f"FFT{flags}/DEST=out w")
                result = self.igor("out")
                self.assertEqual(result.dtype, np.float64)
                np.testing.assert_allclose(result, expected, atol=1e-12)
        # Any flag but /Z: W_FFT, the source kept.
        self.ok("FFT/MAG w")
        np.testing.assert_allclose(self.igor("W_FFT"), np.abs(spectrum), atol=1e-12)
        np.testing.assert_array_equal(self.igor("w"), values)
        self.assertIn("one at a time", self.run_lines("FFT/MAG/REAL w"))

    def test_complex_wave_is_rotated_unless_z(self) -> None:
        self.ok(
            "Make/D/C/N=8 zz = cmplx(p, p^2 - 3)",
            'SetScale/P x 0, 0.5, "m", zz',
            "FFT/DEST=Z1 zz",
            "FFT/Z/DEST=Z0 zz",
        )
        values = np.arange(8) + 1j * (np.arange(8) ** 2 - 3)
        expected = dft(values, (0,))
        np.testing.assert_allclose(self.igor("Z0"), expected, atol=1e-10)
        np.testing.assert_allclose(self.igor("Z1"), np.roll(expected, 4), atol=1e-10)  # x=0 at N/2
        x, units = self.x("Z1")
        np.testing.assert_allclose(x, 0.25 * (np.arange(8) - 4))  # 1/(8·0.5) steps
        self.assertEqual(units, "1/m")  # as Igor writes it
        x, _units = self.x("Z0")
        np.testing.assert_allclose(x, 0.25 * np.arange(8))
        # IFFT: 8 points (a power of 2) give complex values, rotated back by
        # N/2 first unless /Z, whatever the first x (as Igor 9.05 does).
        self.ok("IFFT/DEST=back Z1", "IFFT/Z/DEST=backz Z0", "IFFT/DEST=back0 Z0")
        np.testing.assert_allclose(self.igor("back"), values, atol=1e-12)
        np.testing.assert_allclose(self.igor("backz"), values, atol=1e-12)
        # A spectrum rotated by N/2 is the signal times (−1)^n.
        np.testing.assert_allclose(self.igor("back0"), values * (-1.0) ** np.arange(8), atol=1e-12)
        x, units = self.x("back")
        np.testing.assert_allclose(x, 0.5 * np.arange(8))
        self.assertEqual(units, "m")  # 1/m back to m

    def test_image_of_a_real_wave(self) -> None:
        # Real 4×6: (1 + 4/2) × 6, rows from zero frequency, columns centred.
        self.ok(
            "Make/D/N=(4,6) m = p + 2*q^2 - p*q + cos(p*q)",
            'SetScale/P x 0, 2, "um", m; SetScale/P y 1, 0.5, "s", m',
            "FFT/DEST=M2 m",
        )
        rows, columns = np.indices((4, 6))
        values = rows + 2 * columns ** 2 - rows * columns + np.cos(rows * columns)
        expected = np.roll(dft(values, (0, 1))[:3], 3, axis=1)
        result = self.igor("M2")
        self.assertEqual(result.shape, (3, 6))
        np.testing.assert_allclose(result, expected, atol=1e-10)
        x, x_units = self.x("M2")
        y, y_units = self.y("M2")
        np.testing.assert_allclose(x, np.arange(3) / 8.0)  # 1/(4·2)
        np.testing.assert_allclose(y, (np.arange(6) - 3) / 3.0)  # 1/(6·0.5)
        self.assertEqual((x_units, y_units), ("um", "Hz"))  # um is kept
        # And back: real 4×6 with the original steps (in s).
        self.ok("IFFT/DEST=mb M2")
        np.testing.assert_allclose(self.igor("mb"), values, atol=1e-10)
        np.testing.assert_allclose(self.x("mb")[0], 2.0 * np.arange(4))
        self.assertEqual((self.x("mb")[1], self.y("mb")[1]), ("um", "s"))  # Hz back to s
        np.testing.assert_allclose(self.y("mb")[0], 0.5 * np.arange(6))
        # Without flags the image itself becomes its transform.
        self.ok("FFT m")
        np.testing.assert_allclose(self.igor("m"), expected, atol=1e-10)

    def test_rows_and_columns(self) -> None:
        self.ok("Make/D/N=(4,6) m = p - q + p*q")
        rows, columns = np.indices((4, 6))
        values = rows - columns + rows * columns
        self.ok("FFT/COLS/DEST=cc m", "FFT/ROWS/DEST=rr m")
        np.testing.assert_allclose(self.igor("cc"), dft(values, (0,))[:3], atol=1e-10)
        np.testing.assert_allclose(self.igor("rr"), dft(values, (1,))[:, :4], atol=1e-10)
        self.ok("IFFT/COLS/DEST=cb cc", "IFFT/ROWS/DEST=rb rr")
        np.testing.assert_allclose(self.igor("cb"), values, atol=1e-10)
        np.testing.assert_allclose(self.igor("rb"), values, atol=1e-10)
        self.assertIn("need /DEST", self.run_lines("FFT/ROWS m"))
        self.ok("IFFT/ROWS rr")  # IFFT's default name
        np.testing.assert_allclose(self.igor("M_RowFFT"), values, atol=1e-10)

    def test_window_padding_and_range(self) -> None:
        self.ok("Make/D/N=10 w = 1 + p + sin(p)")
        values = 1 + np.arange(10) + np.sin(np.arange(10))
        hanning = 0.5 * (1 - np.cos(2 * np.pi * np.arange(10) / 10))
        self.ok("FFT/WINF=Hanning/DEST=h w")
        np.testing.assert_allclose(self.igor("h"), dft(values * hanning, (0,))[:6], atol=1e-10)
        self.ok("FFT/PAD={16}/DEST=pad w")
        np.testing.assert_allclose(self.igor("pad"), dft(np.r_[values, np.zeros(6)], (0,))[:9], atol=1e-10)
        self.ok("FFT/RP=[2,9]/DEST=seg w")
        np.testing.assert_allclose(self.igor("seg"), dft(values[2:10], (0,))[:5], atol=1e-10)
        self.assertIn("even number of points", self.run_lines("FFT/RP=[2,8]/DEST=seg w"))
        self.assertIn("no window named", self.run_lines("FFT/WINF=Gauss/DEST=h w"))

    def test_errors(self) -> None:
        self.ok("Make/D/N=7 odd = p", "Make/D/N=8 bad = p", "bad[3] = NaN", "Make/D/N=8 ok8 = p")
        for line, message in (
            ("FFT odd", "must be even"),
            ("FFT bad", "NaN or INF"),
            ("FFT/HCC ok8", "hypercomplex"),
            ("FFT/OUT=9 ok8", "/OUT is 1"),
            ("FFT/DEST=ok8 ok8", "cannot be the source"),
            ("IFFT ok8", "must be complex"),
            ("IFFT/C/R ok8", "not both"),
        ):
            with self.subTest(line=line):
                self.assertIn(message, self.run_lines(line))

    def test_ifft_number_of_points(self) -> None:
        # Igor's "magic numbers": 2^n points → complex, others → real
        # 2·(N−1) points; /R and /C choose.
        self.ok("Make/D/C/N=8 s8 = cmplx(p, 1)", "Make/D/C/N=9 s9 = cmplx(p, 0)")
        self.ok("IFFT/DEST=a s8", "IFFT/R/DEST=b s8", "IFFT/DEST=c s9", "IFFT/C/DEST=d s9")
        self.assertTrue(np.iscomplexobj(self.igor("a")))
        self.assertEqual(self.igor("a").size, 8)
        self.assertFalse(np.iscomplexobj(self.igor("b")))
        self.assertEqual(self.igor("b").size, 14)
        self.assertEqual(self.igor("c").size, 16)
        self.assertTrue(np.iscomplexobj(self.igor("d")))
        self.assertEqual(self.igor("d").size, 9)
        # The definition, f[k] = (1/N) Σ F[n] exp(−2πi kn/N), of the spectrum
        # rotated back by N/2 (4 points for 9), as Igor does even though s9
        # starts at x = 0.
        spectrum = np.roll(np.arange(9) + 0j, -4)
        k = np.arange(9)
        expected = np.exp(-2j * np.pi * np.outer(k, k) / 9) @ spectrum / 9
        np.testing.assert_allclose(self.igor("d"), expected, atol=1e-12)

    def test_windows(self) -> None:
        n = np.arange(12)
        np.testing.assert_allclose(igor_fourier.window("Cos2", 12), igor_fourier.window("Hanning", 12), atol=1e-15)
        np.testing.assert_allclose(igor_fourier.window("hamming", 12), 0.54 - 0.46 * np.cos(2 * np.pi * n / 12))
        np.testing.assert_allclose(
            igor_fourier.window("Bartlett", 12), np.where(n <= 6, 2 * n / 12, 2 - 2 * n / 12)
        )
        np.testing.assert_allclose(
            igor_fourier.window("Blackman492", 12),
            0.35875 - 0.48829 * np.cos(2 * np.pi * n / 12) + 0.14128 * np.cos(4 * np.pi * n / 12)
            - 0.01168 * np.cos(6 * np.pi * n / 12),
        )
        poisson = igor_fourier.window("Poisson3", 12)
        self.assertAlmostEqual(poisson[6], 1.0)
        self.assertAlmostEqual(poisson[0], math.exp(-3.0))
        for name in igor_fourier.window_names():
            with self.subTest(name=name):
                self.assertEqual(igor_fourier.window(name, 12).shape, (12,))
        with self.assertRaises(ValueError):
            igor_fourier.window("nosuch", 4)


class WaveStatsComplexTests(_Console):
    def setUp(self) -> None:
        super().setUp()
        self.ok("Make/D/C/N=4 zc = cmplx(p, -2*p)")
        p = np.arange(4.0)
        self.parts = {
            1: p, 2: -2 * p, 4: np.sqrt(5.0) * p, 8: np.arctan2(-2 * p, p),
        }

    def printed_value(self, name: str) -> float:
        return float(self.run_lines(f"Print/D {name}").strip())

    def test_each_part(self) -> None:
        for method, values in self.parts.items():
            with self.subTest(method=method):
                self.ok(f"WaveStats/Q/C={method} zc")
                self.assertAlmostEqual(self.printed_value("V_avg"), values.mean(), places=12)
                self.assertAlmostEqual(self.printed_value("V_max"), values.max(), places=12)
                self.assertAlmostEqual(self.printed_value("V_sdev"), values.std(ddof=1), places=12)
                table = self.igor("M_WaveStats")
                self.assertEqual(table.shape, (33, 1))  # a column per part
                self.assertAlmostEqual(table[3, 0], values.mean(), places=12)
                # The confidence interval of the mean: the real part's only.
                self.assertEqual(np.isnan(table[24, 0]), method != 1)

    def test_several_parts_and_the_default(self) -> None:
        # /C=12: the variables are the magnitude's, M_WaveStats has the
        # magnitude and the phase.
        self.ok("WaveStats/Q/C=12 zc")
        self.assertAlmostEqual(self.printed_value("V_avg"), self.parts[4].mean(), places=12)
        self.assertEqual(self.printed_value("V_numINFs"), 0.0)
        table = self.igor("M_WaveStats")
        self.assertEqual(table.shape, (33, 2))
        np.testing.assert_allclose(table[3], [self.parts[4].mean(), self.parts[8].mean()])
        np.testing.assert_allclose(table[12], [self.parts[4].max(), self.parts[8].max()])
        # Without /C: the real part, no M_WaveStats (made new here).
        self.ok("KillWaves M_WaveStats", "WaveStats/Q zc")
        self.assertAlmostEqual(self.printed_value("V_avg"), 1.5, places=12)
        self.assertNotIn("M_WaveStats", [item.name for item in self.experiment.items()])
        # Real waves: /C has no effect.
        self.ok("Make/D/N=3 rw = p", "WaveStats/Q/C=4 rw")
        self.assertAlmostEqual(self.printed_value("V_avg"), 1.0)
        self.assertNotIn("M_WaveStats", [item.name for item in self.experiment.items()])
        self.assertIn("/C is a sum", self.run_lines("WaveStats/Q/C=16 zc"))


class IgorReferenceTests(_Console):
    """Results of the same commands in Igor Pro 9.05 (8 December 2026)."""

    def test_scaled_modes(self) -> None:
        self.ok(
            "Make/O/D/N=12 w12 = exp(-((p-4)/2)^2) + 0.3*cos(p)",
            "FFT/OUT=6/DEST=d6 w12", "FFT/OUT=7/DEST=d7 w12",
        )
        np.testing.assert_allclose(self.igor("d7"), [
            11.689165834664895, 15.274836136961708, 3.0100143571240277, 0.40823672924229515,
            0.016134908714614263, 0.01024302193788095, 0.004839969560851966,
        ], rtol=1e-12)
        np.testing.assert_allclose(self.igor("d6"), [
            3.418942209904241, 3.908303485780206, 1.7349392949391709, 0.6389340570374185,
            0.12702326052583543, 0.10120781559682508, 0.06956988975736533,
        ], rtol=1e-12)

    def test_sign_and_ifft_rotation(self) -> None:
        self.ok("Make/O/D/N=32 sn = sin(2*pi*3*p/32); FFT/DEST=bc sn")
        self.assertAlmostEqual(complex(self.igor("bc")[3]), 16j, places=12)
        self.ok("Make/O/D/C/N=8 s8 = cmplx(p, 1); IFFT/DEST=ia s8")
        np.testing.assert_allclose(self.igor("ia"), [
            3.5 + 1j, 0.5 - 1.2071067811865475j, -0.5 + 0.5j, 0.5 - 0.20710678118654735j,
            -0.5 + 0j, 0.5 + 0.20710678118654746j, -0.5 - 0.5j, 0.5 + 1.2071067811865475j,
        ], atol=1e-14)
        self.ok(
            "Make/O/D/C/N=8 zz = cmplx(p, p^2 - 3); FFT/Z/DEST=ez0 zz; IFFT/DEST=eb0 ez0",
        )
        np.testing.assert_allclose(self.igor("eb0"), [
            -3j, -1 + 2j, 2 + 1j, -3 - 6j, 4 + 13j, -5 - 22j, 6 + 33j, -7 - 46j,
        ], atol=1e-12)

    def test_wavestats_confidence_interval(self) -> None:
        self.ok("Make/O/D/C/N=4 zc = cmplx(p, -2*p)", "WaveStats/Q/C=1 zc")
        table = self.igor("M_WaveStats")
        np.testing.assert_allclose(
            table[[3, 4, 24, 25], 0],
            [1.5, 1.2909944487358056, -0.5542602567605202, 3.55426025676052], rtol=1e-12,
        )


class MatrixOpComplexTests(_Console):
    def test_complex_results_stay_complex(self) -> None:
        self.ok("Make/D/N=(2,3) A = p + 10*q", "MatrixOp/O tc = A * cmplx(0, 1)")
        rows, columns = np.indices((2, 3))
        np.testing.assert_array_equal(self.igor("tc"), 1j * (rows + 10 * columns))
        self.assertEqual(self.igor("tc").dtype, np.complex128)
        self.assertEqual(
            self.run_lines("MatrixOp/O/P=1 c = cmplx(1, 2)").strip(), "c={(1,2)}"
        )
        self.ok("MatrixOp/O m = mag(tc)")
        np.testing.assert_allclose(self.igor("m"), rows + 10 * columns)


class BothPartsTests(_Console):
    """Commands made for real numbers took the real part of a complex wave
    and set the imaginary one to 0, or stopped with a Python traceback."""

    def setUp(self) -> None:
        super().setUp()
        guard = warnings.catch_warnings()
        guard.__enter__()
        self.addCleanup(guard.__exit__, None, None, None)
        complex_data.install_cast_guard()  # as in athina
        self.cw = np.array([1 + 2j, 3 - 1j, -2 + 4j])
        self.session.add(self.cw, name="cw")
        self.ok("Make/D/C/N=(3,2,2) image = cw[p] * (q + 1) * (r + 1)")

    def test_both_parts_are_worked_on(self) -> None:
        # Igor: "complex waves have their real and imaginary components
        # differentiated individually"; Integrate and Smooth likewise.
        for command, values in (
            ("Differentiate w", [2 - 3j, -1.5 + 1j, -5 + 5j]),
            ("Differentiate/METH=1 w", [2 - 3j, -5 + 5j, -5 + 5j]),
            ("Integrate w", [1 + 2j, 4 + 1j, 2 + 5j]),
            ("Integrate/METH=1 w", [0, 2 + 0.5j, 2.5 + 2j]),
            ("Integrate/METH=2 w", [0, 1 + 2j, 4 + 1j, 2 + 5j]),
            ("Smooth 1, w", [2 + 0.5j, 1.25 + 1j, 0.5 + 1.5j]),
            ("Smooth/B 3, w", [7 / 3, (2 + 5j) / 3, (4 + 2j) / 3]),
            ("Smooth/M=0 3, w", [2 + 0.5j, 1 + 2j, 0.5 + 1.5j]),
        ):
            with self.subTest(command=command):
                self.ok("Duplicate/O cw, w", command)
                np.testing.assert_allclose(self.igor("w"), values, rtol=1e-14)
        self.ok("Integrate cw /D=sums", "Differentiate/DIM=1 image")
        np.testing.assert_array_equal(self.igor("sums"), [1 + 2j, 4 + 1j, 2 + 5j])
        np.testing.assert_array_equal(self.igor("image")[:, :, 1], np.stack([2 * self.cw] * 2, axis=1))
        # INF in one part leaves the other alone.
        self.session.add(np.array([1 + 1j, complex(math.inf, 2), 1 + 3j]), name="peak")
        self.ok("Integrate peak")
        np.testing.assert_array_equal(self.igor("peak").imag, [1, 3, 6])

    def test_functions_give_complex_numbers(self) -> None:
        self.session.add(np.array([complex(math.nan, math.inf)]), name="odd")
        for expression, value in (
            ("sum(cw)", "(2,5)"),
            ("sum(cw, 1, 2)", "(1,3)"),
            ("mean(cw) * 3", "(2,5)"),
            ("area(cw)", "(2.5,2)"),
            ("faverage(cw)", "(1.25,1)"),
            ("norm(cw)^2", "35"),
            ("cw[0.5]", "(2,0.5)"),
            ("numtype(odd[0])", "(2,1)"),
            ("poly(cw, cmplx(0, 1))", "(4,1)"),  # 1+2i + (3-i)i + (-2+4i)i²
            ("poly(cw, 2)", "-1"),  # in real numbers the coefficients are too
        ):
            with self.subTest(expression=expression):
                self.assertEqual(self.run_lines(f"Print {expression}").strip(), value)
        self.ok("Make/D/C/N=2 between = cw[p + 0.5]", "Make/D/C/N=2 sums = sum(cw, p, p + 1)")
        np.testing.assert_array_equal(self.igor("between"), [2 + 0.5j, 0.5 + 1.5j])
        np.testing.assert_array_equal(self.igor("sums"), [4 + 1j, 1 + 3j])

    def test_complex_noise_has_noise_of_its_own_in_each_part(self) -> None:
        # As Igor's page says; both parts held the same noise.
        for noise in ("gnoise", "enoise"):
            self.ok(
                f"SetRandomSeed 1; Make/O/D/C/N=50 a = {noise}(cmplx(1, 2))",
                f"SetRandomSeed 1; Make/O/D/C/N=50 b = cmplx({noise}(1), {noise}(2))",
            )
            np.testing.assert_array_equal(self.igor("a"), self.igor("b"))
            self.assertFalse(np.allclose(self.igor("a").imag, 2 * self.igor("a").real))

    def test_real_values_only_is_said_in_a_line(self) -> None:
        self.ok("Make/I/N=3 whole; Make/D/N=3 rw")
        for command in (
            "MatrixFilter/N=3 median image", "ImageStats image", "ImageTransform averageImage image",
            "Sort cw, cw", "MakeIndex cw, order", "Histogram cw", "FindLevel cw, 1", "FindPeak cw",
            "Print WaveMax(cw)", "Print median(cw)", "Print interp(1, cw, cw)", "Print BinarySearch(cw, 1)",
            "Print limit(cw[0], 0, 1)", "rw = floor(cw)", "Print cw[cw]",
        ):
            with self.subTest(command=command):
                output = self.run_lines(command)
                self.assertIn("takes real values only", output)
                self.assertEqual(len(output.splitlines()), 1)
        # An integer wave took the real part without a word.
        for command in ("whole = cw", "rw[1,] = rw[p-1] + cw[p]"):
            with self.subTest(command=command):
                self.assertIn("cannot be stored in a real wave", self.run_lines(command))
        np.testing.assert_array_equal(self.igor("cw"), self.cw)
        np.testing.assert_array_equal(self.igor("whole"), 0)

    def test_the_cosine_of_an_angle_is_no_angle(self) -> None:
        # cos and exp kept the unit rad: their averages were circular means.
        phase = ImageStack(np.linspace(-1.5, 1.5, 48).reshape(1, 6, 8), name="phase")
        phase.data_array.attrs["units"] = "rad"
        experiment = Experiment()
        experiment.add_stack(phase, name="phase")
        console = WaveConsole(PyAthinaSession(experiment), mode="python")
        for line in ("c = np.cos(phase)", "z = np.exp(1j * phase)", "twice = 2 * phase"):
            console.push(line)
        units = {item.name: item.stack.data_array.attrs.get("units") for item in experiment.items()}
        self.assertEqual(units, {"phase": "rad", "c": None, "z": None, "twice": "rad"})


class ComplexViewCommandTests(_Console):
    def setUp(self) -> None:
        super().setUp()
        self.calls = []
        self.count = 1

        def request(item, kind, view):
            self.calls.append((item.name if item is not None else None, kind, view))
            return self.count

        self.session.complex_view_requested = request
        self.ok("Make/C/N=(4,4) img = cmplx(p, q)", "Make/N=(4,4) realimg", "Make/C/N=8 cw = cmplx(p, 1)")

    def test_modify_image(self) -> None:
        for mode, view in enumerate(("magnitude", "real", "imaginary", "phase")):
            self.ok(f"ModifyImage img, imCmplxMode={mode}")
            self.assertEqual(self.calls[-1], ("img", "image", view))
        self.ok("ModifyImage realimg, imCmplxMode=3")  # no effect on real data
        self.assertEqual(len(self.calls), 4)
        for line, message in (
            ("ModifyImage img, ctab={*,*,Grays,0}", "imCmplxMode only"),
            ("ModifyImage img, imCmplxMode=4", "imCmplxMode is 0"),
            ("ModifyImage cw, imCmplxMode=1", "not an image"),
        ):
            with self.subTest(line=line):
                self.assertIn(message, self.run_lines(line))
        self.count = 0
        self.assertIn("no window shows 'img'", self.run_lines("ModifyImage img, imCmplxMode=1"))

    def test_modify_graph(self) -> None:
        self.ok("ModifyGraph cmplxMode(cw)=4", "ModifyGraph cmplxMode=3", "ModifyGraph cmplxMode(cw)=0, cmplxMode=1")
        self.assertEqual(
            self.calls,
            [("cw", "curve", "phase"), (None, "curve", "magnitude"),
             ("cw", "curve", "real_imaginary"), (None, "curve", "real")],
        )
        self.assertIn("cmplxMode and noLabel only", self.run_lines("ModifyGraph lsize=2"))
        self.assertIn("cmplxMode is 0", self.run_lines("ModifyGraph cmplxMode=5"))
        self.assertIn("not a curve", self.run_lines("ModifyGraph cmplxMode(img)=1"))
        self.count = 0
        self.assertIn("no window shows a curve in front", self.run_lines("ModifyGraph cmplxMode=1"))

    def test_instance_numbers(self) -> None:
        # Igor's w#n was cut off at the #, which starts a comment elsewhere.
        self.ok(
            "ModifyImage img#0, imCmplxMode=1", "ModifyGraph cmplxMode(cw#1)=3 // a comment",
            "ModifyGraph cmplxMode($\"cw\"#0)=4 # another", "ModifyGraph cmplxMode(cw)=1#2nd",
        )
        self.assertEqual(
            self.calls,
            [("img", "image", "real"), ("cw", "curve", "magnitude"), ("cw", "curve", "phase"),
             ("cw", "curve", "real")],
        )
        self.ok("Make/N=2 w1=p#2 points", "realimg = 2 #2")
        np.testing.assert_array_equal(self.igor("w1"), [0, 1])


class ComplexViewWindowTests(MainWindowTestCase):
    def test_commands_change_the_windows(self) -> None:
        values = (np.arange(12.0).reshape(1, 3, 4) * (1 - 1j)).astype(np.complex64)
        item_id = self.window.add_stack_to_experiment(ImageStack(values, name="obj"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_phase_degrees(True)
        wave = xr.DataArray(np.arange(4) * (1 + 2j), dims=("x",), coords={"x": np.arange(4.0)})
        curve = self.window.experiment.add_profile(wave, name="cw", kind="console")
        self.window.display_experiment_item(curve.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[curve.item_id]
        console = WaveConsole(self.window.script_session, mode="igor")
        stream = StringIO()
        with redirect_stdout(stream):
            console.push("ModifyImage obj, imCmplxMode=3")
            console.push("ModifyGraph cmplxMode(cw)=3")
        self.assertEqual(stream.getvalue(), "")
        self.assertEqual(display.complex_view, "phase")
        self.assertFalse(display.phase_degrees)  # Igor's phase is in radians
        self.assertEqual(viewer.curve_view, "magnitude")
        np.testing.assert_allclose(viewer._y, np.abs(np.arange(4) * (1 + 2j)))


if __name__ == "__main__":
    unittest.main()
