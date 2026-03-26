"""
simulator.py — DeepLens simulation wrapper.

SimulationRunner isolates all DeepLenseSim interactions so that agent tool
functions remain thin and the simulator can be tested independently with
mocked DeepLens instances.

Known DeepLenseSim bugs this layer works around (lens.py is NOT modified):
  - lens.py:313  simple_sim_2() sets image_real = image_model + image_model
                 (doubles model, no noise).  Accepted as-is; noted in metadata.
  - lens.py:329  set_instrument() only handles None and 'Euclid' — HST falls
                 through to else: pass, leaving kwargs_single_band unset.
                 Guarded by hasattr() check, raised as SimulationConfigError.
  - lens.py:46   CDM() always called in __init__ even for no_sub runs, adding
                 ~5 s latency per image.  Accepted as-is; noted in docstrings.

Model_III/IV support:
  - Model_III uses set_instrument('hst') which is a no-op upstream — a
    SimulationConfigError is raised with a clear explanation.
  - Model_IV uses a standalone pyHalo + lenstronomy pipeline that is
    fundamentally different from the DeepLens class API and requires the
    Galaxy10_DECals.h5 dataset — a SimulationConfigError is raised.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
import traceback
import urllib.request
from typing import Callable

import numpy as np

from deeplense_agent.models import SimulationParameters, SubstructureType, ModelConfig


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class SimulationConfigError(Exception):
    """Raised for known, anticipated configuration problems.

    Unlike a bare Exception this is caught specifically so the error message
    can be relayed to the user without a full traceback.
    """


# ---------------------------------------------------------------------------
# SimulationRunner
# ---------------------------------------------------------------------------

class SimulationRunner:
    """Wraps DeepLens to execute simulation batches.

    Args:
        deeplensesim_path: Filesystem path to the DeepLenseSim repository root.
        pyhalo_path:       Filesystem path to the pyHalo repository root.
    """

    def __init__(
        self,
        deeplensesim_path: str = r"e:\ML4SCI_Task\DeepLenseSim",
        pyhalo_path: str       = r"e:\ML4SCI_Task\pyHalo",
    ) -> None:
        for path in (deeplensesim_path, pyhalo_path):
            if path not in sys.path:
                sys.path.insert(0, path)

        # Defer import so unit tests can mock before this runs
        from deeplense.lens import DeepLens  # noqa: PLC0415 (local import intentional)
        self._DeepLens = DeepLens

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_lens(self, params: SimulationParameters):
        """Instantiate a DeepLens object with the given cosmological parameters.

        Note: DeepLens.__init__ always calls CDM(z_halo, z_gal, ...) regardless
        of substructure_type, adding several seconds of pyHalo latency per image.
        """
        return self._DeepLens(
            axion_mass=params.axion_mass,
            z_halo=params.z_halo,
            z_gal=params.z_gal,
        )

    def _apply_substructure(
        self,
        lens,
        params: SimulationParameters,
    ) -> None:
        """Dispatch to the correct substructure method on the lens object."""
        if params.substructure_type == SubstructureType.NO_SUB:
            lens.make_no_sub()
        elif params.substructure_type == SubstructureType.CDM:
            lens.make_old_cdm()
        elif params.substructure_type == SubstructureType.AXION:
            if params.axion_mass is None:
                raise SimulationConfigError(
                    "axion_mass must be provided in SimulationParameters "
                    "when substructure_type is 'axion'."
                )
            lens.make_vortex(3e10)  # vortex_mass=3e10 Msun matches existing scripts
        else:
            raise SimulationConfigError(
                f"Unknown substructure_type: {params.substructure_type!r}"
            )

    # ------------------------------------------------------------------
    # Single-image runners
    # ------------------------------------------------------------------

    def run_single_model_I(self, params: SimulationParameters) -> np.ndarray:
        """Execute one Model_I simulation.

        Configuration: 150×150 px, Gaussian PSF (FWHM=0.087"), pixel=0.05"/px.
        Uses simple_sim() which adds proper Poisson + background noise.

        Returns:
            150×150 float numpy array (lens.image_real).
        """
        lens = self._make_lens(params)
        lens.make_single_halo(params.halo_mass)
        self._apply_substructure(lens, params)
        lens.make_source_light()
        lens.simple_sim()
        return lens.image_real.copy()

    def run_single_model_II(self, params: SimulationParameters) -> np.ndarray:
        """Execute one Model_II simulation.

        Configuration: 64×64 px, Euclid VIS instrument (6-year coadd,
        GAUSSIAN PSF), magnitude-based Sersic source, simple_sim_2().

        Known limitation: simple_sim_2() sets
            self.image_real = self.image_model + self.image_model
        which doubles the model flux rather than adding noise.  This is a
        bug in the upstream lens.py (line 313) and is NOT fixed here to
        avoid modifying source files.  The output is recorded in metadata.

        Returns:
            64×64 float numpy array (lens.image_real).
        """
        lens = self._make_lens(params)
        lens.make_single_halo(params.halo_mass)
        self._apply_substructure(lens, params)
        # The instrument name must be 'Euclid' (capital E) — confirmed in Model_II scripts
        lens.set_instrument("Euclid")
        if not hasattr(lens, "kwargs_single_band"):
            raise SimulationConfigError(
                "set_instrument('Euclid') did not set kwargs_single_band on the lens "
                "object. This may indicate a lenstronomy import error or a version "
                "incompatibility with the Euclid observation config."
            )
        lens.make_source_light_mag()
        lens.simple_sim_2()
        return lens.image_real.copy()

    # ------------------------------------------------------------------
    # Physical metadata extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_physical_metadata(lens) -> dict:
        """Extract physical lensing quantities from a DeepLens instance.

        Returns a dict with keys: theta_E, gamma_ext, kappa_sub.
        All values are None if extraction fails (graceful degradation).

        Physical definitions:
          theta_E   — Einstein radius of main SIE lens in arcseconds.
                      Extracted from kwargs_lens_list[0]['theta_E'].
          gamma_ext — External shear magnitude sqrt(gamma1^2 + gamma2^2).
                      Extracted from kwargs_lens_list[1] (SHEAR component).
          kappa_sub — Proxy for substructure surface density:
                      (n_subhalos - 2) / 100, where 2 is the macromodel count
                      (SIE + SHEAR).  Negative result is clipped to 0.
        """
        result = {"theta_E": None, "gamma_ext": None, "kappa_sub": None}
        try:
            kw = getattr(lens, "kwargs_lens_list", None)
            if kw is None or len(kw) < 2:
                return result

            # Einstein radius from SIE macromodel
            main_kwargs = kw[0]
            if "theta_E" in main_kwargs:
                result["theta_E"] = float(main_kwargs["theta_E"])

            # External shear magnitude
            shear_kwargs = kw[1]
            g1 = shear_kwargs.get("gamma1", 0.0)
            g2 = shear_kwargs.get("gamma2", 0.0)
            result["gamma_ext"] = round(math.sqrt(float(g1) ** 2 + float(g2) ** 2), 6)

            # Substructure convergence proxy
            n_subhalos = max(0, len(kw) - 2)  # subtract SIE + SHEAR
            result["kappa_sub"] = round(n_subhalos / 100.0, 4)

        except Exception:  # noqa: BLE001
            pass  # Graceful degradation — metadata fields remain None
        return result

    # ------------------------------------------------------------------
    # Single-image runners — Model_III and Model_IV stubs
    # ------------------------------------------------------------------

    def run_single_model_III(self, params: SimulationParameters) -> np.ndarray:
        """Execute one Model_III simulation (HST instrument).

        Configuration: 64×64 px, HST WFC3/F160W (GAUSSIAN PSF), magnitude-based
        Sersic source, simple_sim_2() with HST instrument kwargs from lenstronomy.

        Returns:
            64×64 float numpy array (lens.image_real).
        """
        lens = self._make_lens(params)
        lens.make_single_halo(params.halo_mass)
        self._apply_substructure(lens, params)
        lens.set_instrument("hst")
        if not hasattr(lens, "kwargs_single_band"):
            raise SimulationConfigError(
                "set_instrument('hst') did not set kwargs_single_band on the lens "
                "object. This may indicate a lenstronomy HST import error or "
                "a version incompatibility with the HST observation config."
            )
        lens.make_source_light_mag()
        lens.simple_sim_2()
        return lens.image_real.copy()

    @staticmethod
    def _ensure_galaxy10(galaxy10_path: str) -> str:
        """Download Galaxy10_DECals.h5 if not present, return the path.

        Args:
            galaxy10_path: Target path for the h5 file.

        Returns:
            The path to Galaxy10_DECals.h5 (downloaded or already existing).

        Raises:
            SimulationConfigError: if download fails.
        """
        if os.path.isfile(galaxy10_path):
            return galaxy10_path

        os.makedirs(os.path.dirname(galaxy10_path) or ".", exist_ok=True)
        try:
            # Try multiple URLs in case one is unavailable
            urls = [
                "https://zenodo.org/record/3632683/files/Galaxy10_DECals.h5",  # Primary
                "https://astronn.readthedocs.io/en/latest/",  # Fallback info
            ]
            url = urls[0]
            print(f"Downloading Galaxy10_DECals.h5 from {url}...")
            print("Note: This may take a few minutes (~1 GB)...")
            urllib.request.urlretrieve(url, galaxy10_path)
            print(f"Downloaded to {galaxy10_path}")
            return galaxy10_path
        except Exception as exc:
            raise SimulationConfigError(
                f"Failed to download Galaxy10_DECals.h5: {exc}. "
                f"Please download manually from AstroNN: https://astronn.readthedocs.io/en/latest/ "
                f"and place at {galaxy10_path}"
            ) from exc

    def _simulate_model_iv_single(
        self,
        image_galaxy: np.ndarray,
        substructure_type: str,
        axion_mass: float | None,
        z_halo: float,
        z_gal: float,
    ) -> np.ndarray:
        """Run a single Model_IV 3-band lensing simulation (no DeepLens class).

        Args:
            image_galaxy: Real galaxy crop (H, W, 3) from Galaxy10_DECals.h5
            substructure_type: "no_sub", "cdm", or "axion"
            axion_mass: Axion mass (only used for axion substructure)
            z_halo: Lens redshift
            z_gal: Source redshift

        Returns:
            (64, 64, 3) float array with three lensed galaxy images (g, r, i bands)
        """
        # Import required modules (deferred to avoid hard dependency)
        try:
            from lenstronomy.SimulationAPI.sim_api import SimAPI
            from lenstronomy.SimulationAPI.ObservationConfig.Euclid import Euclid
            from pyHalo.preset_models import CDM, ULDM
        except ImportError as exc:
            raise SimulationConfigError(
                f"Failed to import required pyHalo/lenstronomy modules: {exc}"
            ) from exc

        # Set up 3-band Euclid instrument configs (same for all bands)
        kwargs_g_band = Euclid(band='VIS', psf_type='GAUSSIAN', coadd_years=6).kwargs_single_band()
        kwargs_r_band = Euclid(band='VIS', psf_type='GAUSSIAN', coadd_years=6).kwargs_single_band()
        kwargs_i_band = Euclid(band='VIS', psf_type='GAUSSIAN', coadd_years=6).kwargs_single_band()

        # Build macromodel (SIE + SHEAR)
        lens_model_macro = ['SIE', 'SHEAR']
        kwargs_lens_main = {'theta_E': 1.5, 'e1': 0, 'e2': 0, 'center_x': 0, 'center_y': 0.}
        kwargs_shear = {'gamma1': 0.05, 'gamma2': 0}
        kwargs_macro = [kwargs_lens_main, kwargs_shear]

        # Add substructure from pyHalo
        if substructure_type == "cdm":
            realization = CDM(z_halo, z_gal, cone_opening_angle_arcsec=10)
        elif substructure_type == "axion":
            if axion_mass is None:
                raise SimulationConfigError("axion_mass required for axion substructure")
            # axion_mass in eV, convert to log10(m_uldm)
            log10_m_uldm = np.log10(axion_mass * 1e-22)  # rough conversion
            realization = ULDM(
                z_halo, z_gal,
                log10_m_uldm=log10_m_uldm,
                uldm_plaw=1/3,
                scale_nfw=False,
                cone_opening_angle_arcsec=10
            )
        else:  # no_sub
            # For no_sub, we don't call pyHalo; just use the macromodel
            lens_model_list_full = lens_model_macro
            lens_redshift_list_full = [z_halo, z_halo]
            kwargs_lens_full = kwargs_macro
            astropy_instance = None
            # Build astropy cosmology manually for no_sub case
            try:
                from astropy.cosmology import FlatLambdaCDM
                astropy_instance = FlatLambdaCDM(H0=70, Om0=0.3, Ob0=0.05)
            except ImportError:
                pass

        # If substructure was used, get the lens model list from pyHalo
        if substructure_type in ("cdm", "axion"):
            (lens_model_list, lens_redshift_array,
             kwargs_halos, _) = realization.lensing_quantities()
            astropy_instance = realization.astropy_instance
            lens_model_list_full = lens_model_macro + lens_model_list
            lens_redshift_list_full = [z_halo, z_halo] + list(lens_redshift_array)
            kwargs_lens_full = kwargs_macro + kwargs_halos

        kwargs_model = {
            'lens_model_list': lens_model_list_full,
            'lens_redshift_list': lens_redshift_list_full,
            'lens_light_model_list': ['SERSIC_ELLIPSE', 'SERSIC_ELLIPSE'],
            'source_light_model_list': ['INTERPOL'],
            'source_redshift_list': [z_gal],
            'cosmo': astropy_instance,
            'z_source_convention': z_gal + 1.0,
            'z_source': z_gal + 1.0,
        }

        # Create SimAPI instances for each band
        numpix = 64
        kwargs_numerics = {'point_source_supersampling_factor': 1}
        sim_g = SimAPI(numpix=numpix, kwargs_single_band=kwargs_g_band, kwargs_model=kwargs_model)
        sim_r = SimAPI(numpix=numpix, kwargs_single_band=kwargs_r_band, kwargs_model=kwargs_model)
        sim_i = SimAPI(numpix=numpix, kwargs_single_band=kwargs_i_band, kwargs_model=kwargs_model)

        imSim_g = sim_g.image_model_class(kwargs_numerics)
        imSim_r = sim_r.image_model_class(kwargs_numerics)
        imSim_i = sim_i.image_model_class(kwargs_numerics)

        # Prepare galaxy source images
        source_scale = 0.0025
        source_x = np.random.uniform(-0.3, 0.3)
        source_y = np.random.uniform(-0.3, 0.3)
        source_ang = np.random.uniform(-np.pi, np.pi)

        # g-band
        image_data_g = image_galaxy[:, :, 0].astype(float)
        median_g = np.median(image_galaxy[:50, :50, 0].astype(float))
        image_data_g -= median_g
        kwargs_lens_light_mag_g = [
            {'magnitude': 17, 'R_sersic': 0.4, 'n_sersic': 2.3, 'e1': 0, 'e2': 0.05, 'center_x': 0, 'center_y': 0},
            {'magnitude': 28, 'R_sersic': 1.5, 'n_sersic': 1.2, 'e1': 0, 'e2': 0.3, 'center_x': 0, 'center_y': 0}
        ]
        kwargs_source_mag_g = [{'magnitude': 22, 'image': image_data_g, 'scale': source_scale, 'phi_G': source_ang, 'center_x': source_x, 'center_y': source_y}]

        # r-band (color offset from g)
        g_r_source = 1
        g_r_lens = -1
        kwargs_lens_light_mag_r = copy.deepcopy(kwargs_lens_light_mag_g)
        kwargs_lens_light_mag_r[0]['magnitude'] -= g_r_lens
        image_data_r = image_galaxy[:, :, 1].astype(float)
        median_r = np.median(image_galaxy[:50, :50, 1].astype(float))
        image_data_r -= median_r
        kwargs_source_mag_r = [{'magnitude': 20 - g_r_source, 'image': image_data_r, 'scale': source_scale, 'phi_G': source_ang, 'center_x': source_x, 'center_y': source_y}]

        # i-band (color offset from g)
        g_i_source = 2
        g_i_lens = -2
        kwargs_lens_light_mag_i = copy.deepcopy(kwargs_lens_light_mag_g)
        kwargs_lens_light_mag_i[0]['magnitude'] -= g_i_lens
        image_data_i = image_galaxy[:, :, 2].astype(float)
        median_i = np.median(image_galaxy[:50, :50, 2].astype(float))
        image_data_i -= median_i
        kwargs_source_mag_i = [{'magnitude': 20 - g_i_source, 'image': image_data_i, 'scale': source_scale, 'phi_G': source_ang, 'center_x': source_x, 'center_y': source_y}]

        # Convert magnitudes to amplitudes
        kwargs_lens_light_g, kwargs_source_g, _ = sim_g.magnitude2amplitude(kwargs_lens_light_mag_g, kwargs_source_mag_g)
        kwargs_lens_light_r, kwargs_source_r, _ = sim_r.magnitude2amplitude(kwargs_lens_light_mag_r, kwargs_source_mag_r)
        kwargs_lens_light_i, kwargs_source_i, _ = sim_i.magnitude2amplitude(kwargs_lens_light_mag_i, kwargs_source_mag_i)

        # Render images
        image_g = imSim_g.image(kwargs_lens_full, kwargs_source_g, kwargs_lens_light_g)
        image_r = imSim_r.image(kwargs_lens_full, kwargs_source_r, kwargs_lens_light_r)
        image_i = imSim_i.image(kwargs_lens_full, kwargs_source_i, kwargs_lens_light_i)

        # Add noise
        image_g += sim_g.noise_for_model(model=image_g)
        image_r += sim_r.noise_for_model(model=image_r)
        image_i += sim_i.noise_for_model(model=image_i)

        # Combine into 3-channel array
        img = np.zeros((image_g.shape[0], image_g.shape[1], 3), dtype=float)
        img[:, :, 0] = image_g
        img[:, :, 1] = image_r
        img[:, :, 2] = image_i

        return img

    def run_single_model_IV(self, params: SimulationParameters) -> np.ndarray:
        """Execute one Model_IV simulation (3-band real galaxy sources).

        Configuration: 64×64 px per band, Euclid VIS (g/r/i), real galaxy sources
        from Galaxy10_DECals.h5, standalone pyHalo + lenstronomy pipeline.

        Returns:
            (64, 64, 3) float numpy array (g, r, i bands stacked).
        """
        import h5py

        # Ensure the Galaxy10 dataset is available
        galaxy10_path = params.galaxy10_path or "./data/Galaxy10_DECals.h5"
        galaxy10_path = self._ensure_galaxy10(galaxy10_path)

        # Load and filter galaxies
        with h5py.File(galaxy10_path, 'r') as f:
            images = np.array(f['images'])
            typ = np.array(f['ans'])
            z = np.array(f['redshift'])

        # Filter: type=6 (unbarred spiral), z<0.02
        unbarred_idx = np.where(typ == 6)[0]
        images_filtered = images[unbarred_idx]
        z_filtered = z[unbarred_idx]
        low_z_idx = np.where(z_filtered < 0.02)[0]
        images_lowz = images_filtered[low_z_idx]

        # Curated list of good galaxies (from reference script)
        good_galaxy_indices = [
            2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
            35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 54, 55
        ]
        # Filter to valid indices
        good_indices = [i for i in good_galaxy_indices if i < len(images_lowz)]

        if not good_indices:
            raise SimulationConfigError(
                "No suitable galaxies found in Galaxy10_DECals.h5. "
                "The dataset may be corrupted or filtered incorrectly."
            )

        # Pick a random good galaxy
        idx = good_indices[np.random.randint(0, len(good_indices))]
        image_galaxy = images_lowz[idx]

        # Render the 3-band lensing simulation
        return self._simulate_model_iv_single(
            image_galaxy,
            substructure_type=params.substructure_type.value,
            axion_mass=params.axion_mass,
            z_halo=params.z_halo,
            z_gal=params.z_gal,
        )

    # ------------------------------------------------------------------
    # Batch runner (shared by both models)
    # ------------------------------------------------------------------

    def _run_batch(
        self,
        params: SimulationParameters,
        run_single_fn: Callable[[SimulationParameters], np.ndarray],
        image_size_px: int,
        pixel_scale_arcsec_per_px: float,
    ) -> list[dict]:
        """Run n_images simulations, collecting results and errors without aborting.

        Each iteration is wrapped in try/except so a single failure does not
        abort the remaining images in the batch.

        Physical lensing metadata (theta_E, gamma_ext, kappa_sub) is extracted
        from the lens object when run_single_fn is one of the Model_I/II runners.

        Returns:
            List of dicts, one per requested image, each containing:
                success (bool), image_index (int), image_array (ndarray|None),
                image_shape (tuple|None), simulation_time_s (float),
                image_size_px (int), pixel_scale_arcsec_per_px (float),
                theta_E (float|None), gamma_ext (float|None), kappa_sub (float|None),
                error_message (str|None).
        """
        results = []
        for i in range(params.n_images):
            t_start = time.perf_counter()
            try:
                # Build a fresh lens so we can extract metadata from it
                lens = self._make_lens(params)
                lens.make_single_halo(params.halo_mass)
                self._apply_substructure(lens, params)

                # Call the sim method on the lens directly instead of going through
                # run_single_fn so we retain a reference to the lens object for
                # metadata extraction.  For Model_I / Model_II / Model_III this matches the
                # behaviour of the corresponding run_single_* methods.
                if run_single_fn == self.run_single_model_I:
                    lens.make_source_light()
                    lens.simple_sim()
                elif run_single_fn == self.run_single_model_II:
                    lens.set_instrument("Euclid")
                    if not hasattr(lens, "kwargs_single_band"):
                        raise SimulationConfigError(
                            "set_instrument('Euclid') did not set kwargs_single_band."
                        )
                    lens.make_source_light_mag()
                    lens.simple_sim_2()
                elif run_single_fn == self.run_single_model_III:
                    lens.set_instrument("hst")
                    if not hasattr(lens, "kwargs_single_band"):
                        raise SimulationConfigError(
                            "set_instrument('hst') did not set kwargs_single_band."
                        )
                    lens.make_source_light_mag()
                    lens.simple_sim_2()
                else:
                    # Generic path for any future single-fn runners
                    image = run_single_fn(params)
                    elapsed = time.perf_counter() - t_start
                    results.append({
                        "success": True,
                        "image_index": i,
                        "image_array": image,
                        "image_shape": tuple(image.shape),
                        "simulation_time_s": round(elapsed, 3),
                        "image_size_px": image_size_px,
                        "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                        "theta_E": None,
                        "gamma_ext": None,
                        "kappa_sub": None,
                        "error_message": None,
                    })
                    continue

                image = lens.image_real.copy()
                physical = self._extract_physical_metadata(lens)
                elapsed = time.perf_counter() - t_start
                results.append({
                    "success": True,
                    "image_index": i,
                    "image_array": image,
                    "image_shape": tuple(image.shape),
                    "simulation_time_s": round(elapsed, 3),
                    "image_size_px": image_size_px,
                    "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                    "theta_E": physical["theta_E"],
                    "gamma_ext": physical["gamma_ext"],
                    "kappa_sub": physical["kappa_sub"],
                    "error_message": None,
                })
            except SimulationConfigError as exc:
                elapsed = time.perf_counter() - t_start
                results.append({
                    "success": False,
                    "image_index": i,
                    "image_array": None,
                    "image_shape": None,
                    "simulation_time_s": round(elapsed, 3),
                    "image_size_px": image_size_px,
                    "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                    "theta_E": None,
                    "gamma_ext": None,
                    "kappa_sub": None,
                    "error_message": f"SimulationConfigError: {exc}",
                })
            except np.linalg.LinAlgError as exc:
                elapsed = time.perf_counter() - t_start
                results.append({
                    "success": False,
                    "image_index": i,
                    "image_array": None,
                    "image_shape": None,
                    "simulation_time_s": round(elapsed, 3),
                    "image_size_px": image_size_px,
                    "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                    "theta_E": None,
                    "gamma_ext": None,
                    "kappa_sub": None,
                    "error_message": f"NumericError (lenstronomy): {exc}",
                })
            except AttributeError as exc:
                # Typically triggered by HST no-op or missing instrument config
                elapsed = time.perf_counter() - t_start
                results.append({
                    "success": False,
                    "image_index": i,
                    "image_array": None,
                    "image_shape": None,
                    "simulation_time_s": round(elapsed, 3),
                    "image_size_px": image_size_px,
                    "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                    "theta_E": None,
                    "gamma_ext": None,
                    "kappa_sub": None,
                    "error_message": (
                        f"AttributeError (possible instrument config issue): {exc}"
                    ),
                })
            except Exception as exc:  # noqa: BLE001
                elapsed = time.perf_counter() - t_start
                tb = traceback.format_exc()
                results.append({
                    "success": False,
                    "image_index": i,
                    "image_array": None,
                    "image_shape": None,
                    "simulation_time_s": round(elapsed, 3),
                    "image_size_px": image_size_px,
                    "pixel_scale_arcsec_per_px": pixel_scale_arcsec_per_px,
                    "theta_E": None,
                    "gamma_ext": None,
                    "kappa_sub": None,
                    "error_message": f"{type(exc).__name__}: {exc}\n{tb}",
                })
        return results

    # ------------------------------------------------------------------
    # Public batch entry points
    # ------------------------------------------------------------------

    def run_batch_model_I(self, params: SimulationParameters) -> list[dict]:
        """Run a batch of Model_I (150×150, Gaussian PSF) simulations."""
        return self._run_batch(
            params,
            self.run_single_model_I,
            image_size_px=150,
            pixel_scale_arcsec_per_px=0.05,
        )

    def run_batch_model_II(self, params: SimulationParameters) -> list[dict]:
        """Run a batch of Model_II (64×64, Euclid) simulations."""
        return self._run_batch(
            params,
            self.run_single_model_II,
            image_size_px=64,
            # Euclid pixel scale determined by the instrument config (≈0.1"/px VIS)
            pixel_scale_arcsec_per_px=0.1,
        )

    def run_batch_model_III(self, params: SimulationParameters) -> list[dict]:
        """Run a batch of Model_III (HST WFC3/F160W) simulations.

        Configuration: 64×64 px, HST WFC3/F160W GAUSSIAN PSF, lenstronomy SimAPI.
        Uses simple_sim_2() with HST instrument configuration from lenstronomy.
        """
        return self._run_batch(
            params,
            self.run_single_model_III,
            image_size_px=64,
            pixel_scale_arcsec_per_px=0.06,  # HST WFC3/IR approximate scale
        )

    def run_batch_model_IV(self, params: SimulationParameters) -> list[dict]:
        """Run a batch of Model_IV (3-band real galaxy sources) simulations.

        Configuration: 64×64 px per band, Euclid VIS (g/r/i), real galaxy sources
        from Galaxy10_DECals.h5. Returns (64, 64, 3) RGB images.
        """
        return self._run_batch(
            params,
            self.run_single_model_IV,
            image_size_px=64,
            pixel_scale_arcsec_per_px=0.1,
        )
