"""Unit tests of the backend guard's device-memory model (gpmeep v1.2.0)."""
import importlib.util
import pathlib
import types
import unittest

import numpy as np

_POLICY_PATH = pathlib.Path(__file__).resolve().parents[1] / "backend_policy.py"
_POLICY_SPEC = importlib.util.spec_from_file_location("backend_policy_memory_under_test", _POLICY_PATH)
policy = importlib.util.module_from_spec(_POLICY_SPEC)
_POLICY_SPEC.loader.exec_module(policy)

MIB = 1024 * 1024


class Mirror:
    pass


class Rotate4:
    pass


class Medium(types.SimpleNamespace):
    pass


class LorentzianSusceptibility(types.SimpleNamespace):
    pass


class DrudeSusceptibility(types.SimpleNamespace):
    pass


class GyrotropicLorentzianSusceptibility(LorentzianSusceptibility):
    pass


class MultilevelAtom(types.SimpleNamespace):
    pass


class Source(types.SimpleNamespace):
    pass


class GaussianBeamSource(Source):
    pass


class StrictVector:
    """Like meep.Vector3: comparing with a non-vector raises."""

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.z == other.z

    __hash__ = None


def fake_mp():
    components = {name: index for index, name in enumerate(
        ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Dx", "Dy", "Dz", "Bx", "By", "Bz"))}
    return types.SimpleNamespace(
        ALL=-1, Low=0, High=1, X=0, Y=1, Z=2, R=4, Medium=Medium, Source=Source,
        GaussianBeamSource=GaussianBeamSource, LorentzianSusceptibility=LorentzianSusceptibility,
        DrudeSusceptibility=DrudeSusceptibility, **components)


def vector(x=0.0, y=0.0, z=0.0):
    return types.SimpleNamespace(x=x, y=y, z=z)


def layer(thickness, direction=-1, side=-1):
    return types.SimpleNamespace(thickness=thickness, direction=direction, side=side)


def susceptibility(cls=LorentzianSusceptibility, **overrides):
    values = dict(frequency=1.0, gamma=0.1, sigma_diag=vector(1, 1, 1), sigma_offdiag=vector())
    values.update(overrides)
    return cls(**values)


def medium(e_terms=0, h_terms=0, epsilon=1.0, mu=1.0):
    return Medium(
        E_susceptibilities=[susceptibility(frequency=i + 1) for i in range(e_terms)],
        H_susceptibilities=[susceptibility(DrudeSusceptibility, frequency=i + 1) for i in range(h_terms)],
        epsilon_diag=vector(epsilon, epsilon, epsilon), epsilon_offdiag=vector(),
        mu_diag=vector(mu, mu, mu), mu_offdiag=vector(),
        D_conductivity_diag=vector(), B_conductivity_diag=vector())


def rotated_media():
    media = []
    for angle in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        # Rotate a uniaxial tensor I + u u^T, preserving the ten poles.
        x, y, z = np.cos(angle) / np.sqrt(2), np.sin(angle) / np.sqrt(2), 1 / np.sqrt(2)
        mat = medium()
        mat.E_susceptibilities = [susceptibility(
            frequency=20 + i, sigma_diag=vector(1 + x * x, 1 + y * y, 1 + z * z),
            sigma_offdiag=vector(x * y, x * z, y * z)) for i in range(10)]
        media.append(mat)
    return media


def simulation(**overrides):
    values = dict(
        resolution=100.0, cell_size=vector(2.88, 2.88, 2.88), dimensions=3, geometry=[],
        default_material=medium(), extra_materials=[], boundary_layers=[], symmetries=[],
        force_complex_fields=False, k_point=False, m=0, dft_objects=[],
        sources=[], force_all_components=False,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


def dft_fields(components, frequencies, where=None, center=None, size=None):
    def _add_dft_fields():
        pass
    return types.SimpleNamespace(
        args=[components, where, center, size, frequencies, True, 0, False], func=_add_dft_fields)


class MemoryEstimateTest(unittest.TestCase):
    def setUp(self):
        self.mp = fake_mp()

    def estimate(self, sim, local_cells=None):
        cells = policy._global_cells(sim) if local_cells is None else local_cells
        return policy._estimated_device_bytes(self.mp, sim, cells)

    def test_policy_version(self):
        self.assertEqual(policy.POLICY_VERSION, "gpmeep-v110-explicit-backend-guard-v32")

    def test_plain_vacuum_counts_fields_and_fixed_overhead_only(self):
        sim = simulation()
        cells = 288 ** 3
        self.assertEqual(policy._material_tensor_count(sim), 0)
        self.assertEqual(self.estimate(sim), cells * policy.FIELD_BYTES_PER_CELL + policy.FIXED_DEVICE_BYTES)

    def test_material_tensor_arrays_are_counted_only_when_a_medium_needs_them(self):
        self.assertEqual(policy._material_tensor_count(simulation(default_material=medium(epsilon=12.0))), 1)
        self.assertEqual(policy._material_tensor_count(simulation(default_material=medium(mu=2.0))), 1)
        self.assertEqual(policy._material_tensor_count(simulation(default_material=medium(epsilon=12.0, mu=2.0))), 2)
        self.assertEqual(policy._material_tensor_count(simulation(default_material=medium(1, 1))), 2)
        self.assertEqual(policy._material_tensor_count(simulation(geometry=[types.SimpleNamespace(material=medium())])), 1)
        self.assertEqual(policy._material_tensor_count(simulation(material_function=lambda point: None)), 1)
        self.assertEqual(policy._material_tensor_count(simulation(epsilon_input_file="eps.h5")), 1)
        unknown = types.SimpleNamespace(E_susceptibilities=[], H_susceptibilities=[])
        self.assertEqual(policy._material_tensor_count(simulation(default_material=unknown)), 2)
        dielectric = simulation(default_material=medium(epsilon=12.0))
        cells = policy._global_cells(dielectric)
        self.assertEqual(self.estimate(dielectric),
                         cells * (policy.FIELD_BYTES_PER_CELL + policy.MATERIAL_TENSOR_BYTES_PER_CELL)
                         + policy.FIXED_DEVICE_BYTES)

    def test_large_vacuum_problem_measured_at_half_the_device_is_allowed(self):
        # 640^3 vacuum with 16-cell PML used 11848 MiB on a 24 GiB device.
        sim = simulation(cell_size=vector(6.4, 6.4, 6.4), boundary_layers=[layer(0.16)])
        estimate = self.estimate(sim)
        self.assertGreater(estimate, 11848 * MIB)
        self.assertLess(estimate, int(24 * 1024 ** 3 * policy.DEVICE_CAPACITY_FRACTION))

    def test_problem_refused_by_the_v11_constant_now_fits_a_24_gib_device(self):
        sim = simulation(boundary_layers=[layer(0.16)])
        device = 24 * 1024 ** 3
        self.assertGreater(288 ** 3 * 1024, int(device * 0.80))
        self.assertLess(self.estimate(sim), int(device * policy.DEVICE_CAPACITY_FRACTION))

    def test_estimate_stays_above_measured_device_memory(self):
        # Measured on an RTX 3090 Ti (docs of the paper repository, 2026-11-20).
        cases = [
            (simulation(cell_size=vector(8, 8, 8), boundary_layers=[layer(0.16)]), 21826 * MIB),
            (simulation(cell_size=vector(3.2, 3.2, 3.2), boundary_layers=[layer(0.32)]), 2528 * MIB),
            (simulation(cell_size=vector(2.56, 2.56, 2.56), boundary_layers=[layer(0.16)],
                        geometry=[types.SimpleNamespace(material=medium(6))]), 5120 * MIB),
            (simulation(cell_size=vector(2.56, 2.56, 2.56), boundary_layers=[layer(0.16)],
                        default_material=medium(2)), 3140 * MIB),
        ]
        for sim, measured in cases:
            self.assertGreater(self.estimate(sim), measured)

    def test_susceptibility_terms_are_merged_across_medium_objects(self):
        gold = medium(6)
        sim = simulation(geometry=[types.SimpleNamespace(material=gold), types.SimpleNamespace(material=gold)],
                         extra_materials=[medium(1, 1)])
        self.assertEqual(policy._susceptibility_term_count(sim), 7)

    def test_material_grid_media_are_followed(self):
        grid = types.SimpleNamespace(medium1=medium(2), medium2=medium(3))
        sim = simulation(geometry=[types.SimpleNamespace(material=grid)])
        self.assertEqual(policy._susceptibility_term_count(sim), 3)

    def test_rotated_media_merge_and_different_gamma_adds_one_term(self):
        media = rotated_media()
        sim = simulation(geometry=[types.SimpleNamespace(material=mat) for mat in media])
        self.assertEqual(policy._susceptibility_term_count(sim), 10)
        changed = medium()
        changed.E_susceptibilities = [susceptibility(frequency=20, gamma=0.2)]
        sim.extra_materials = [changed]
        self.assertEqual(policy._susceptibility_term_count(sim), 11)

    def test_e_and_h_and_drude_and_lorentzian_are_separate(self):
        mat = medium()
        mat.E_susceptibilities = [susceptibility(), susceptibility(DrudeSusceptibility)]
        mat.H_susceptibilities = [susceptibility()]
        self.assertEqual(policy._susceptibility_term_count(simulation(default_material=mat)), 3)

    def test_equivalence_uses_converter_defaults_and_flags(self):
        base = susceptibility()
        equivalent = susceptibility(bias=vector(), noise_amp=0.0, id=99,
                                    sigma_diag=vector(2, 3, 4), sigma_offdiag=vector(1, 2, 3),
                                    drude=True, saturated_gyrotropy=True, is_file=True)
        # These three Python flags are ignored by the C++ converter: Drude
        # comes from the class name, saturation from alpha, is_file is false.
        self.assertEqual(policy._susceptibility_equivalence_key(base),
                         policy._susceptibility_equivalence_key(equivalent))
        for changes in (dict(frequency=2), dict(gamma=0.2), dict(noise_amp=0.2),
                        dict(alpha=0.0), dict(alpha=0.1), dict(bias=vector(0, 0, 1))):
            with self.subTest(changes=changes):
                self.assertNotEqual(policy._susceptibility_equivalence_key(base),
                                    policy._susceptibility_equivalence_key(susceptibility(**changes)))
        self.assertNotEqual(policy._susceptibility_equivalence_key(susceptibility(alpha=0.1)),
                            policy._susceptibility_equivalence_key(susceptibility(alpha=0.2)))
        # Base Susceptibility and MultilevelAtom have no frequency or gamma.
        del base.frequency, base.gamma
        self.assertEqual(policy._susceptibility_equivalence_key(base),
                         policy._susceptibility_equivalence_key(susceptibility(frequency=0, gamma=0)))

    def test_gyrotropic_bias_is_part_of_equivalence(self):
        mat = medium()
        mat.E_susceptibilities = [susceptibility(GyrotropicLorentzianSusceptibility, bias=bias)
                                 for bias in (vector(1, 0, 0), vector(0, 1, 0), vector(0, 0, 1),
                                              vector(0, 0, 2), vector(0, 0, 1))]
        self.assertEqual(policy._susceptibility_term_count(simulation(default_material=mat)), 4)

    def test_multilevel_transitions_and_populations_are_part_of_equivalence(self):
        values = dict(from_level=0, to_level=1, transition_rate=0.1, frequency=2.0,
                      sigma_diag=vector(1, 2, 3), gamma=0.2, pumping_rate=0.3)
        def atom(transitions=None, populations=None):
            return susceptibility(MultilevelAtom,
                                  transitions=transitions if transitions is not None else [types.SimpleNamespace(**values)],
                                  initial_populations=populations if populations is not None else [1.0, 0.0])
        base = policy._susceptibility_equivalence_key(atom())
        self.assertEqual(base, policy._susceptibility_equivalence_key(atom()))
        for name, value in (('from_level', 1), ('to_level', 2), ('transition_rate', 0.4),
                            ('frequency', 3), ('sigma_diag', vector(3, 2, 1)),
                            ('gamma', 0.4), ('pumping_rate', 0.4)):
            with self.subTest(field=name):
                changed = types.SimpleNamespace(**dict(values, **{name: value}))
                self.assertNotEqual(base, policy._susceptibility_equivalence_key(atom([changed])))
        self.assertNotEqual(base, policy._susceptibility_equivalence_key(atom(populations=[0.0, 1.0])))
        first = types.SimpleNamespace(**values)
        second = types.SimpleNamespace(**dict(values, frequency=3))
        self.assertNotEqual(policy._susceptibility_equivalence_key(atom([first, second])),
                            policy._susceptibility_equivalence_key(atom([second, first])))
        self.assertNotEqual(base, policy._susceptibility_equivalence_key(atom([])))

    def test_unclassifiable_terms_count_separately_even_when_repeated(self):
        for term in (object(), LorentzianSusceptibility(), susceptibility(frequency=object()),
                     susceptibility(gamma=float('nan')), susceptibility(bias=object()),
                     susceptibility(transitions=[object()], initial_populations=[]),
                     susceptibility(transitions=[], initial_populations=None)):
            with self.subTest(term=term):
                mat = medium()
                mat.E_susceptibilities = [term, term]
                self.assertIsNone(policy._susceptibility_equivalence_key(term))
                self.assertEqual(policy._susceptibility_term_count(simulation(default_material=mat)), 2)

    def test_offdiagonal_device_bytes_are_unioned_per_merged_term(self):
        for dimensions in (2, 3):
            for complex_fields in (False, True):
                for pairs, expected in ((0, 48), (1, 48), (2, 52), (3, 60)):
                    with self.subTest(dimensions=dimensions, complex=complex_fields, pairs=pairs):
                        media = [medium(1)]
                        for axis in ('x', 'y', 'z')[:pairs]:
                            mat = medium(1)
                            setattr(mat.E_susceptibilities[0].sigma_offdiag, axis, 1)
                            media.append(mat)
                        sim = simulation(dimensions=dimensions, extra_materials=media,
                                         force_all_components=True, force_complex_fields=complex_fields)
                        self.assertEqual(policy._susceptibility_term_count(sim), 1)
                        factor = 2 if complex_fields else 1
                        cells = policy._global_cells(sim)
                        per_cell = (self.estimate(sim) - policy.FIXED_DEVICE_BYTES) / cells
                        susceptibility_bytes = per_cell - factor * 44 - 40
                        self.assertEqual(susceptibility_bytes, 96 if complex_fields else expected)
                        self.assertGreaterEqual(susceptibility_bytes, factor * 24 + 12 + 8 * pairs)

    def test_reviewer_grid_with_rotated_media_fits_and_bounds_device_arrays(self):
        # 4000 * 3950 = 15.8 million cells, six metal poles shared by two
        # objects, twenty rotations of ten distinct layer poles. No PML/DFT
        # or symmetry reduction; full sigma tensors exercise the largest cost.
        gold = medium(6)
        gold.E_susceptibilities[0] = susceptibility(DrudeSusceptibility)
        sim = simulation(dimensions=2, resolution=100, cell_size=vector(40, 39.5),
                         geometry=[types.SimpleNamespace(material=mat)
                                   for mat in [gold, gold] + rotated_media()],
                         sources=[Source(component=self.mp.Hz)])
        cells = 15_800_000
        self.assertEqual(policy._global_cells(sim), cells)
        self.assertEqual(policy._susceptibility_term_count(sim), 16)
        self.assertEqual(policy._two_d_families(self.mp, sim), {'Hz', 'Ez'})
        estimate = self.estimate(sim)
        self.assertEqual(estimate, policy.FIXED_DEVICE_BYTES + cells * (44 + 40 + 6 * 48 + 10 * 60))
        device_arrays = cells * (44 + 40 + 6 * 36 + 10 * 60)
        self.assertGreaterEqual(estimate, policy.FIXED_DEVICE_BYTES + device_arrays)
        self.assertGreater(estimate, 4.6 * 1024 ** 3)
        self.assertLess(estimate, 24 * 1024 ** 3 * policy.DEVICE_CAPACITY_FRACTION)

    def test_callable_material_without_declared_media_adds_no_terms(self):
        sim = simulation(geometry=[types.SimpleNamespace(material=lambda point: None)])
        self.assertEqual(policy._susceptibility_term_count(sim), 0)

    def test_absorber_fraction_for_all_sides_and_one_side(self):
        sim = simulation(cell_size=vector(1, 1, 1), boundary_layers=[layer(0.1)])
        self.assertAlmostEqual(policy._absorber_cell_fraction(self.mp, sim), 1 - 0.8 ** 3)
        sim = simulation(cell_size=vector(1, 1, 1), boundary_layers=[layer(0.1, direction=2, side=1)])
        self.assertAlmostEqual(policy._absorber_cell_fraction(self.mp, sim), 0.1)

    def test_unrecognized_layer_direction_is_counted_on_every_axis(self):
        sim = simulation(cell_size=vector(1, 1, 1), boundary_layers=[layer(0.1, direction=99)])
        self.assertAlmostEqual(policy._absorber_cell_fraction(self.mp, sim), 1 - 0.8 ** 3)

    def test_cylindrical_grid_uses_r_and_z(self):
        sim = simulation(cell_size=vector(2, 0, 3), dimensions=-2)
        self.assertEqual(policy._grid_axis_cells(sim), [("x", 200), ("z", 300)])
        sim.boundary_layers = [layer(0.1, direction=4, side=1)]
        self.assertAlmostEqual(policy._absorber_cell_fraction(self.mp, sim), 0.05)

    def test_symmetries_shrink_the_stored_grid(self):
        plain = self.estimate(simulation())
        reduced = self.estimate(simulation(symmetries=[Mirror(), Mirror(), Rotate4()]))
        self.assertEqual(policy._symmetry_reduction(simulation(symmetries=[Mirror(), Mirror(), Rotate4()])), 16)
        self.assertLess(reduced - policy.FIXED_DEVICE_BYTES, (plain - policy.FIXED_DEVICE_BYTES) / 15)

    def test_complex_fields_double_field_and_susceptibility_terms(self):
        base = simulation(default_material=medium(2))
        real = self.estimate(base) - policy.FIXED_DEVICE_BYTES
        for changed in (dict(force_complex_fields=True), dict(k_point=vector(0.1, 0, 0)),
                        dict(dimensions=-2, cell_size=vector(2.88, 0, 2.88), m=1)):
            sim = simulation(default_material=medium(2), **changed)
            cells = policy._global_cells(sim)
            per_cell = (self.estimate(sim) - policy.FIXED_DEVICE_BYTES) / cells
            expected = (policy.COMPLEX_FIELD_FACTOR * (policy.FIELD_BYTES_PER_CELL + 2 * policy.SUSCEPTIBILITY_BYTES_PER_CELL)
                        + policy.MATERIAL_TENSOR_BYTES_PER_CELL)
            self.assertAlmostEqual(per_cell, expected)
        self.assertAlmostEqual(real / policy._global_cells(base),
                               policy.FIELD_BYTES_PER_CELL + 2 * policy.SUSCEPTIBILITY_BYTES_PER_CELL
                               + policy.MATERIAL_TENSOR_BYTES_PER_CELL)
        self.assertFalse(policy._uses_complex_fields(simulation(k_point=vector(0, 0, 0))))

    def test_k_point_vector_that_cannot_be_compared_with_none(self):
        self.assertTrue(policy._uses_complex_fields(simulation(k_point=StrictVector(0.2, 0.1, 0))))
        self.assertFalse(policy._uses_complex_fields(simulation(k_point=StrictVector())))
        self.assertFalse(policy._uses_complex_fields(simulation(k_point=None)))

    def test_dft_regions_count_points_frequencies_and_components(self):
        frequencies = types.SimpleNamespace(size=20)
        face = types.SimpleNamespace(center=vector(), size=vector(0, 1.28, 1.28))
        monitor = types.SimpleNamespace(args=(frequencies, [face] * 6), func=None)
        sim = simulation(dft_objects=[monitor])
        expected = 6 * 128 * 128 * 20 * policy.DFT_COMPONENT_BOUND * policy.DFT_BYTES_PER_SAMPLE
        self.assertEqual(policy._dft_device_bytes(sim, policy._global_cells(sim)), expected)
        measured_flux_box_extra = (1946 - 1312) * MIB  # 100 frequencies, same box, measured
        frequencies.size = 100
        self.assertGreater(policy._dft_device_bytes(sim, policy._global_cells(sim)), measured_flux_box_extra)

    def test_dft_fields_without_a_volume_stores_the_whole_cell(self):
        monitor = dft_fields([1, 2, 3], np.arange(5))
        sim = simulation(dft_objects=[monitor])
        cells = policy._global_cells(sim)
        self.assertEqual(policy._dft_device_bytes(sim, cells), cells * 5 * 3 * policy.DFT_BYTES_PER_SAMPLE)

    def test_dft_fields_volume_given_by_center_and_size_or_by_where(self):
        frequencies = list(range(10))
        by_size = dft_fields([1, 2, 3], frequencies, center=StrictVector(), size=StrictVector(1.0, 1.0, 0.6))
        where = types.SimpleNamespace(center=StrictVector(), size=StrictVector(1.0, 1.0, 0.6))
        # where takes precedence even when a conflicting size is supplied.
        by_where = dft_fields([1, 2, 3], frequencies, where=where, size=StrictVector())
        expected = 100 * 100 * 60 * 10 * 3 * policy.DFT_BYTES_PER_SAMPLE
        for monitor in (by_size, by_where):
            sim = simulation(dft_objects=[monitor])
            self.assertEqual(policy._dft_device_bytes(sim, policy._global_cells(sim)), expected)
        measured_extra = (1648 - 1312) * MIB  # 128^3 points, 3 components, 5 frequencies, measured
        self.assertGreater(128 ** 3 * 5 * 3 * policy.DFT_BYTES_PER_SAMPLE, measured_extra)

    def test_dft_fields_point_and_frequency_containers(self):
        cases = [(list(range(8)), 8), (tuple(range(8)), 8), (np.arange(8), 8),
                 (0.5, 1), (np.float64(0.5), 1)]
        for frequencies, count in cases:
            with self.subTest(frequencies=frequencies):
                monitor = dft_fields([self.mp.Ex, self.mp.Ey], frequencies,
                                     center=StrictVector(0.2, 0.3), size=StrictVector())
                sim = simulation(dimensions=2, cell_size=vector(40.96, 40.96), dft_objects=[monitor])
                self.assertEqual(policy._dft_device_bytes(sim, policy._global_cells(sim)),
                                 count * 2 * policy.DFT_BYTES_PER_SAMPLE)

    def test_two_d_source_components_and_combinations(self):
        for family, names in (("Hz", ("Ex", "Ey", "Hz", "Dx", "Dy", "Bz")),
                              ("Ez", ("Ez", "Hx", "Hy", "Dz", "Bx", "By"))):
            for name in names:
                with self.subTest(component=name):
                    sim = simulation(sources=[Source(component=getattr(self.mp, name))])
                    self.assertEqual(policy._two_d_families(self.mp, sim), {family})
        for components, expected in (((self.mp.Ex, self.mp.Hz), {"Hz"}),
                                     ((self.mp.Hx, self.mp.Ez), {"Ez"}),
                                     ((self.mp.Hz, self.mp.Ez), {"Hz", "Ez"})):
            sim = simulation(sources=[Source(component=c) for c in components])
            self.assertEqual(policy._two_d_families(self.mp, sim), expected)

    def test_two_d_gaussian_beam_polarizations(self):
        for polarization, expected in ((vector(1, 1j, 0), {"Hz"}), (vector(0, 0, 1j), {"Ez"}),
                                       (vector(1, 0, 1), {"Hz", "Ez"}),
                                       (vector(0, 1, 1), {"Hz", "Ez"}), (vector(), {"Hz"})):
            with self.subTest(polarization=polarization):
                sim = simulation(sources=[GaussianBeamSource(beam_E0=polarization)])
                self.assertEqual(policy._two_d_families(self.mp, sim), expected)

    def test_two_d_unknown_sources_require_both_families(self):
        class CustomSource(Source):
            pass
        class CustomBeam(GaussianBeamSource):
            pass
        for sources in ([], None, [object()], [Source(component=99)], [Source()],
                        [CustomSource(component=self.mp.Hz)], [CustomBeam(beam_E0=vector(1))],
                        [GaussianBeamSource()], [GaussianBeamSource(beam_E0=object())],
                        [Source(component=self.mp.Hz), object()]):
            with self.subTest(sources=sources):
                self.assertEqual(policy._two_d_families(self.mp, simulation(sources=sources)), {"Hz", "Ez"})

    def test_two_d_forced_components_and_k_point(self):
        for overrides, expected in ((dict(force_all_components=True), {"Hz", "Ez"}),
                                    (dict(k_point=StrictVector(0, 0, 0.1)), {"Hz", "Ez"}),
                                    (dict(k_point=StrictVector(0.1, 0.2, 0)), {"Hz"}),
                                    (dict(k_point=StrictVector()), {"Hz"}),
                                    (dict(k_point=None), {"Hz"}),
                                    (dict(k_point=False), {"Hz"}),
                                    (dict(k_point=object()), {"Hz", "Ez"})):
            with self.subTest(overrides=overrides):
                sim = simulation(sources=[Source(component=self.mp.Hz)], **overrides)
                self.assertEqual(policy._two_d_families(self.mp, sim), expected)

    def test_two_d_configured_material_inputs_require_both_families(self):
        for name in ("material_function", "epsilon_func", "epsilon_input_file"):
            for value in (lambda point: None, "eps.h5", 0, None, False, ""):
                with self.subTest(name=name, value=value):
                    sim = simulation(sources=[Source(component=self.mp.Hz)], **{name: value})
                    expected = {"Hz"} if value is None or value is False or value == "" else {"Hz", "Ez"}
                    self.assertEqual(policy._two_d_families(self.mp, sim), expected)

    def test_two_d_unknown_named_media_require_both_families(self):
        class CustomMedium(Medium):
            pass
        unknowns = [object(), lambda point: medium(), Medium(), CustomMedium(**vars(medium())),
                    types.SimpleNamespace(medium1=medium(), medium2=medium())]
        for unknown in unknowns:
            for overrides in (dict(default_material=unknown), dict(extra_materials=[unknown]),
                              dict(geometry=[types.SimpleNamespace(material=unknown)])):
                with self.subTest(overrides=overrides):
                    sim = simulation(sources=[Source(component=self.mp.Hz)], **overrides)
                    self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz", "Ez"})

    def test_two_d_plain_media_and_susceptibilities(self):
        mat = medium(2, 2, epsilon=12, mu=2)
        mat.epsilon_diag = vector(2, 3, 4)
        mat.epsilon_offdiag = vector(0j, 0j, 0j)
        for overrides in (dict(default_material=mat), dict(extra_materials=[mat]),
                          dict(geometry=[types.SimpleNamespace(material=mat)])):
            sim = simulation(sources=[Source(component=self.mp.Hz)], **overrides)
            self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz"})

    def test_two_d_monitors_without_sources_require_both_families(self):
        sim = simulation(dft_objects=[dft_fields([self.mp.Hz], [1], size=vector())])
        self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz", "Ez"})

    def test_two_d_offdiagonal_tensors_require_both_families(self):
        for name in ("epsilon_offdiag", "mu_offdiag"):
            for axis in ("x", "y", "z"):
                with self.subTest(tensor=name, axis=axis):
                    mat = medium()
                    setattr(getattr(mat, name), axis, 1j)
                    sim = simulation(default_material=mat, sources=[Source(component=self.mp.Hz)])
                    self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz", "Ez"})

    def test_two_d_unknown_or_coupled_susceptibilities_require_both_families(self):
        class CustomLorentzian(LorentzianSusceptibility):
            pass
        class CustomDrude(DrudeSusceptibility):
            pass
        terms = [object(), CustomLorentzian(sigma_offdiag=vector()), CustomDrude(sigma_offdiag=vector()),
                 LorentzianSusceptibility(), DrudeSusceptibility()]
        for cls in (LorentzianSusceptibility, DrudeSusceptibility):
            for axis in ("x", "y", "z"):
                offdiag = vector()
                setattr(offdiag, axis, 1j)
                terms.append(cls(sigma_offdiag=offdiag))
        for name in ("E_susceptibilities", "H_susceptibilities"):
            for term in terms:
                with self.subTest(name=name, term=term):
                    mat = medium()
                    setattr(mat, name, [term])
                    sim = simulation(default_material=mat, sources=[Source(component=self.mp.Hz)])
                    self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz", "Ez"})

    def test_two_d_single_family_estimates_bound_measured_memory(self):
        cases = [("vacuum", 0, 1, 0.05, "Hz", 23.7), ("vacuum", 0, 1, 0.05, "Ez", 20.7),
                 ("epsilon 12", 0, 12, 0.05, "Hz", 31.5), ("epsilon 12", 0, 12, 0.05, "Ez", 24.7),
                 ("Au", 6, 1, 0.05, "Hz", 177.8), ("Au", 6, 1, 0.05, "Ez", 97.7),
                 ("Au", 6, 1, 0.15, "Hz", 183.3)]
        cells = 4096 ** 2
        for name, terms, epsilon, pml_fraction, component, bytes_per_cell in cases:
            with self.subTest(medium=name, pml=pml_fraction, component=component):
                sim = simulation(dimensions=2, resolution=4096, cell_size=vector(1, 1),
                                 default_material=medium(terms, epsilon=epsilon),
                                 boundary_layers=[layer(pml_fraction)],
                                 sources=[Source(component=getattr(self.mp, component))])
                self.assertEqual(policy._global_cells(sim), cells)
                measured = 350 * MIB + bytes_per_cell * cells
                self.assertGreaterEqual(self.estimate(sim), measured)
                if component == "Hz":
                    self.assertLessEqual(self.estimate(sim), 1.6 * measured)

    def test_family_factor_only_scales_per_cell_memory(self):
        monitor = dft_fields([self.mp.Ez], list(range(8)), size=vector())
        for complex_fields in (False, True):
            sim = simulation(dimensions=2, cell_size=vector(2.88, 2.88), default_material=medium(2, 1),
                             sources=[Source(component=self.mp.Hz)], boundary_layers=[layer(0.16)],
                             force_complex_fields=complex_fields, dft_objects=[monitor], symmetries=[Mirror()])
            cells = policy._global_cells(sim)
            # A monitor of the other family must not force its allocation.
            self.assertEqual(policy._two_d_families(self.mp, sim), {"Hz"})
            single = self.estimate(sim)
            sim.force_all_components = True
            both = self.estimate(sim)
            unscaled = policy.FIXED_DEVICE_BYTES + 8 * policy.DFT_BYTES_PER_SAMPLE
            self.assertAlmostEqual(single - unscaled, (both - unscaled) * 0.5, delta=1)

    def test_three_d_and_two_d_both_families_keep_original_estimate(self):
        for dimensions, sources in ((3, [Source(component=self.mp.Hz)]),
                                    (2, [Source(component=self.mp.Hz), Source(component=self.mp.Ez)])):
            with self.subTest(dimensions=dimensions):
                sim = simulation(dimensions=dimensions, sources=sources, default_material=medium(2, 1),
                                 boundary_layers=[layer(0.16)], force_complex_fields=True,
                                 dft_objects=[dft_fields([self.mp.Ex], [1, 2], size=vector())])
                cells = policy._global_cells(sim)
                per_cell = (policy.COMPLEX_FIELD_FACTOR * (policy.FIELD_BYTES_PER_CELL
                            + 3 * policy.SUSCEPTIBILITY_BYTES_PER_CELL
                            + policy._absorber_cell_fraction(self.mp, sim) * policy.ABSORBER_EXTRA_BYTES_PER_CELL)
                            + 2 * policy.MATERIAL_TENSOR_BYTES_PER_CELL)
                expected = int(np.ceil(cells * per_cell)) + 2 * policy.DFT_BYTES_PER_SAMPLE + policy.FIXED_DEVICE_BYTES
                self.assertEqual(self.estimate(sim), expected)


if __name__ == "__main__":
    unittest.main()
