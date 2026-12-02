"""Run: venv/bin/python -m unittest discover -s tests -p test_tessellated_interface_field.py"""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plot_tessellated_interface_field import (
    Window, assemble_field, display_extent, interpolate, load_eigenvector, load_exports,
    mode_extent, plot_field,
)


class InterfaceFieldTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prefix = self.root / "templates"
        self.params = dict(format_version=4, window_radius=1, patch_radius=1, fringe=0,
                           template_count=4, nm=11, n_rad=1, m_ang=1, modes=2,
                           omega0=1.841, beta=1.841, theta=.61, a1_x=1, a1_y=0,
                           up_a2_x=0.2, up_a2_y=1, down_a2_x=0.4, down_a2_y=-1.2)
        self.write_table(f"{self.prefix}_parameters.csv", [self.params])
        self.axis = np.array([-3., 0., 3.])
        self.tangent = np.linspace(-.5, .5, 5)
        metadata = []
        # Two upper disks, one lower disk: different numbers of local basis columns.
        for k in range(4):
            count = 2 if k < 2 else 1
            metadata.append(dict(window_index=k, source_y=1-k, source_count=count, basis_count=2*count))
            base = f"{self.prefix}_patch_{k}"
            np.savetxt(f"{base}_normal_axis.csv", self.axis[None, :], delimiter=",")
            np.savetxt(f"{base}_tangent_axis.csv", self.tangent[None, :], delimiter=",")
            sources = [dict(disk=a, mesh_index=a, basis_start=2*a, radius=0.1 + 0.03*a,
                            center_x=0.25 + 0.5*a, center_y=0.3 if k < 2 else -0.3,
                            source_speed=0.5 + a) for a in range(count)]
            self.write_table(f"{base}_sources.csv", sources)
            self.write_table(f"{base}_disks.csv", [dict(radius=s["radius"], center_x=s["center_x"],
                                                       center_y=s["center_y"], v_b=s["source_speed"])
                                                 for s in sources])
            xx, yy = np.meshgrid(self.tangent, self.axis)
            for s in range(2*count):
                field = (10*k + s + 1) + xx + 2j*yy
                np.savetxt(f"{base}_basis_{s}_real.csv", field.real, delimiter=",")
                np.savetxt(f"{base}_basis_{s}_imag.csv", field.imag, delimiter=",")
        self.write_table(f"{self.prefix}_windows.csv", metadata)
        self.params, self.windows = load_exports(self.prefix)
        self.rows = []
        for x in [0]:
            for y in range(-1, 2):
                k = 1-y
                ox, oy = (x + 0.2*y, y) if y >= 0 else (x + 0.4*(-y-1), -1.2*(-y-1))
                for a, disk in enumerate(self.windows[k].sources):
                    for s in range(2):
                        self.rows.append(dict(dof=len(self.rows), cell_x=x, cell_y=y,
                                              template_id=k, origin_x=ox, origin_y=oy, disk=a, basis=s,
                                              source_speed=disk["source_speed"], real=x + 2*y + a + 1,
                                              imag=s + y - x))
        self.mode = self.root / "mode.csv"
        self.write_table(self.mode, self.rows[::-1])

    @staticmethod
    def write_table(path, rows):
        with open(path, "w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_full_patch_uses_each_disk_speed_phase_and_cell_origin(self):
        sites, radius = load_eigenvector(self.mode, self.params, self.windows)
        self.assertEqual(radius, 1)
        self.assertEqual(len(sites), 3)
        self.assertEqual([len(self.windows[k].basis) for k in range(4)], [4, 4, 2, 2])
        x, y, field, coverage = assemble_field(sites, self.windows, (-0.2, 0.2, -0.2, 0.2), 0.2)
        expected = np.zeros(field.shape, dtype=complex)
        for row in self.rows:
            # Direct analytical evaluation, independent of the interpolator and site grouping.
            tangent = x[None, :] - row["origin_x"]
            image = np.floor(tangent + .5)
            local = (10*row["template_id"] + 2*row["disk"] + row["basis"] + 1
                     + tangent - image + 2j*(y[:, None] - row["origin_y"]))
            expected += (row["source_speed"] * complex(row["real"], row["imag"]) * local
                         * np.exp(1j * self.params["theta"] * image))
        np.testing.assert_allclose(field, expected, rtol=1e-13, atol=1e-12)
        np.testing.assert_array_equal(coverage, 3)

    def test_missing_duplicate_or_mismatched_mapping_is_rejected(self):
        cases = [self.rows[:-1], self.rows + [self.rows[0]],
                 [dict(self.rows[0], source_speed=99)] + self.rows[1:],
                 [dict(self.rows[0], template_id=0)] + self.rows[1:]]
        for rows in cases:
            with self.subTest(rows=len(rows)):
                self.write_table(self.mode, rows)
                with self.assertRaises(ValueError):
                    load_eigenvector(self.mode, self.params, self.windows)

    def test_frequency_metadata_must_match(self):
        self.mode.write_text("# nm=11, omega0=2.0\n" + self.mode.read_text())
        with self.assertRaisesRegex(ValueError, "omega0"):
            load_eigenvector(self.mode, self.params, self.windows)

    def test_viewport_square_or_requested_period_count_without_repeating_amplitudes(self):
        sites, _ = load_eigenvector(self.mode, self.params, self.windows)
        square = display_extent(sites, self.windows, 1)
        self.assertAlmostEqual(square[1]-square[0], square[3]-square[2])
        self.assertAlmostEqual(square[0], -square[1])
        wide = display_extent(sites, self.windows, 1, 7)
        self.assertEqual(wide[:2], (-3.5, 3.5))
        before = [site["coefficients"].copy() for site in sites]
        assemble_field(sites, self.windows, wide, 1)
        for coefficients, site in zip(before, sites):
            np.testing.assert_array_equal(coefficients, site["coefficients"])

    def test_masks_zero_coefficients_and_uncovered_points(self):
        axis = np.array([-1., 0., 1.])
        field = np.ones((3, 3), dtype=complex)
        field[0, :] = complex(np.nan, np.nan)
        np.testing.assert_allclose(interpolate(axis, axis, field, np.array([0.]), np.array([0.])), 1)
        np.testing.assert_allclose(interpolate(axis, axis, field, np.array([-0.5]), np.array([-0.5])), 1)
        self.assertTrue(np.isnan(interpolate(axis, axis, field, np.array([-0.5]), np.array([-1.]))).all())
        window = Window(axis, axis, np.array([field, np.full((3, 3), np.nan+1j*np.nan)]), [], [])
        sites = [dict(x=0., y=0., window_index=0, coefficients=np.array([1j, 0]))]
        x, y, result, _ = assemble_field(sites, {0: window}, (-2, 2, -2, 2), 1)
        self.assertEqual(result[2, 2], 1j)
        self.assertTrue(np.isnan(result[1, 1]))
        self.assertTrue(np.isnan(result[0, 0]))

    def test_monopole_single_basis_per_disk(self):
        params = dict(self.params, nm=10, n_rad=1, m_ang=0, modes=1)
        windows = {k: Window(w.tangent, w.normal, w.basis[::2], w.sources, w.disks, w.a1, w.theta) for k, w in self.windows.items()}
        rows = [dict(row) for row in self.rows if row["basis"] == 0]
        for i, row in enumerate(rows):
            row["dof"] = i
        self.write_table(self.mode, rows)
        sites, _ = load_eigenvector(self.mode, params, windows)
        self.assertEqual([len(site["coefficients"]) for site in sites[:3]], [1, 2, 2])

    def test_bloch_extension_and_rotation(self):
        phase = .73
        for a1 in [(1., 0.), (.6, .8)]:
            axis = np.linspace(-2, 2, 9)
            window = Window(axis, axis, np.ones((1, 9, 9), complex), [], [], a1, phase)
            sites = [dict(x=0., y=0., window_index=0, coefficients=np.array([1.]))]
            # Two identical small viewports translated by one arbitrary period.
            extent = (-.1, .1, -.1, .1)
            _, _, u, _ = assemble_field(sites, {0: window}, extent, .1)
            translated = (extent[0]+a1[0], extent[1]+a1[0], extent[2]+a1[1], extent[3]+a1[1])
            _, _, v, _ = assemble_field(sites, {0: window}, translated, .1)
            np.testing.assert_allclose(v, np.exp(1j*phase) * u, atol=1e-14)

    def test_legacy_square_exports_still_load(self):
        for k, window in self.windows.items():
            base = f"{self.prefix}_patch_{k}"
            Path(f"{base}_tangent_axis.csv").unlink()
            Path(f"{base}_normal_axis.csv").unlink()
            np.savetxt(f"{base}_axis.csv", self.axis[None, :], delimiter=",")
            for s in range(len(window.basis)):
                for component in ("real", "imag"):
                    np.savetxt(f"{base}_basis_{s}_{component}.csv", np.ones((3, 3)), delimiter=",")
        _, windows = load_exports(self.prefix)
        self.assertEqual(windows[0].basis.shape, (4, 3, 3))

    def test_rectangular_axes_and_period_are_checked(self):
        self.assertEqual(self.windows[0].basis.shape, (4, 3, 5))
        np.savetxt(f"{self.prefix}_patch_0_tangent_axis.csv", np.linspace(-1, 1, 5)[None, :], delimiter=",")
        with self.assertRaisesRegex(ValueError, "one a1 period"):
            load_exports(self.prefix)

    def test_phase_and_finite_area_vectors_are_rejected(self):
        self.mode.write_text("# theta=0.8, format_version=4\n" + self.mode.read_text())
        with self.assertRaisesRegex(ValueError, "theta"):
            load_eigenvector(self.mode, self.params, self.windows)
        self.write_table(self.mode, [dict(row, cell_x=1, origin_x=row["origin_x"]+1) for row in self.rows])
        with self.assertRaisesRegex(ValueError, "transverse strip"):
            load_eigenvector(self.mode, self.params, self.windows)


class ModeCropTests(unittest.TestCase):
    def setUp(self):
        self.x = self.y = np.linspace(-20, 20, 401)
        self.xx, self.yy = np.meshgrid(self.x, self.y)

    def test_crop_does_not_show_unsampled_left_side(self):
        x = np.linspace(-1, 4, 51)
        y = np.linspace(-2, 2, 41)
        field = np.ones((len(y), len(x)))
        self.assertEqual(mode_extent(x, y, field, [], None, 1), (-1, 4, -2, 2))

    def test_symmetric_crop_retains_off_interface_mode(self):
        field = np.exp(-((self.xx - 4)**2 + (self.yy - 8)**2)) * 1j
        field[:5] = np.nan
        extent = mode_extent(self.x, self.y, field, [(4, 8, .1)], np.array([1.]), 1)
        xmin, xmax, ymin, ymax = extent
        self.assertAlmostEqual(xmin, -xmax)
        self.assertAlmostEqual(ymin, -ymax)
        self.assertGreaterEqual(xmax-xmin, 6)
        self.assertGreaterEqual(ymax-ymin, 4)
        inside = ((self.xx >= xmin) & (self.xx <= xmax) & (self.yy >= ymin) & (self.yy <= ymax))
        mass = np.nan_to_num(abs(field)**2)
        self.assertGreaterEqual(mass[inside].sum()/mass.sum(), .99)

    def test_separate_coefficient_peak_and_two_field_peaks_are_kept(self):
        field = (np.exp(-((self.xx+12)**2 + self.yy**2))
                 + np.exp(-((self.xx-12)**2 + self.yy**2)))
        xmin, xmax, ymin, ymax = mode_extent(self.x, self.y, field, [(0, 16, .1)], np.array([1.]), 1)
        self.assertLess(xmin, -12)
        self.assertGreater(xmax, 12)
        self.assertGreater(ymax, 16)

    def test_extended_mode_keeps_full_view_and_tiny_scale_does_not_underflow(self):
        self.assertEqual(mode_extent(self.x, self.y, np.ones_like(self.xx), [], None, 1),
                         (-20, 20, -20, 20))
        field = np.exp(-(self.xx**2 + self.yy**2)) * 1e-200
        extent = mode_extent(self.x, self.y, field, [], None, 1)
        self.assertLess(extent[1]-extent[0], 10)

    def test_backgrounds_shared_limits_and_masked_data(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        field = np.ones((3, 3), dtype=complex)
        field[0, 0] = np.nan
        for norms in (None, np.array([1.])):
            fig = plot_field(np.arange(3), np.arange(3), field, [(1, 1, .1)], "test", norms,
                             extent=(.2, 1.8, .3, 1.7))
            self.addCleanup(plt.close, fig)
            panels = fig.axes[:2 if norms is None else 3]
            for ax in panels:
                np.testing.assert_allclose(ax.get_xlim(), [.2, 1.8])
                np.testing.assert_allclose(ax.get_ylim(), [.3, 1.7])
            self.assertEqual(panels[0].get_facecolor(), to_rgba("black"))
            for ax in panels[:2]:
                np.testing.assert_allclose(ax.collections[0].cmap.get_bad(), ax.get_facecolor())
            if norms is not None:
                self.assertEqual(panels[2].get_facecolor(), to_rgba("black"))
                np.testing.assert_array_equal(panels[2].collections[0].get_sizes(), [18])


if __name__ == "__main__":
    unittest.main()
