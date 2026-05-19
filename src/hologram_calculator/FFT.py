from mimetypes import init
from typing import Any

import cupy as cp
import numpy as np

# When imported as part of the package, the relative import works.
# When running this file directly (e.g. `python FFT.py`), relative imports fail,
# so fall back to importing from the same directory.
try:
    from .cupy_tools import _spotpos_to_grid_out_f32, cis, get_gaussian_amp_l2
except ImportError:
    from cupy_tools import _spotpos_to_grid_out_f32, cis, get_gaussian_amp_l2

# obtain the GPU device name
device = cp.cuda.Device()
print("GPU device:", device)
print("device name:", cp.cuda.runtime.getDeviceProperties(device.id)["name"])


class WGSwithFFT:
    """Compute the initial and final holograms using FFT-based wavefront synthesis.

    I have checked this class works correctly (see WGS_FFT.ipynb), but this is not used
    for main program.
    """

    def __init__(
        self,
        tweezer_site_pos: np.ndarray,
        zero_padding_factor: int,
        wavelength: float,
        focal_length: float,
        magnification: float,
        pixel_size: float,
        phase_max_value: int,
        slm_shape: tuple[int, int],
        *,
        wgs_n_iter: int = 30,
        wgs_verbose: bool = True,
        pupil_radius_fraction: float = 1.0,
        pupil_edge_softness_px: float = 0.0,
    ) -> None:
        """Initialize an FFT-based WGS hologram synthesizer.

        Parameters
        ----------
        tweezer_site_pos : np.ndarray
            Array of shape (N, 4) with rows ``[site_id, x, y, z]`` in meters.
        zero_padding_factor : int
            Zero-padding factor for the FFT grid.
        wavelength : float
            Wavelength in meters.
        focal_length : float
            Focal length in meters.
        magnification : float
            Magnification from SLM plane to atom plane.
        pixel_size : float
            SLM pixel size in meters.
        phase_max_value : int
            Maximum value of SLM phase (e.g. 255 for 8-bit).
        slm_shape : tuple[int, int]
            SLM shape as ``(height, width)``.
        wgs_n_iter : int, optional
            Number of WGS iterations.
        wgs_verbose : bool, optional
            If True, prints/records iteration diagnostics.
        pupil_radius_fraction : float, optional
            Relative radius of a circular pupil (1.0 keeps full SLM region).
        pupil_edge_softness_px : float, optional
            Raised-cosine edge roll-off width in pixels (0 disables).
        """
        tweezer_site_pos = np.asarray(tweezer_site_pos)

        if tweezer_site_pos.ndim != 2 or tweezer_site_pos.shape[1] != 4:
            raise ValueError("tweezer_site_pos must have shape (N, 4)")
        if int(zero_padding_factor) <= 0:
            raise ValueError("zero_padding_factor must be positive")

        self.zero_padding_factor = int(zero_padding_factor)
        self.wavelength = float(wavelength)  # unit = [m]
        self.focal_length = float(focal_length)  # unit = [m]
        self.magnification = float(magnification)
        self.pixel_size = float(pixel_size)  # unit = [m]
        self.phaseMaxValue_int = int(phase_max_value)

        slm_h, slm_w = int(slm_shape[0]), int(slm_shape[1])
        self.slm_shape = (slm_h, slm_w)
        self.fft_shape = (
            slm_h * self.zero_padding_factor,
            slm_w * self.zero_padding_factor,
        )

        self.pupil_radius_fraction = float(pupil_radius_fraction)
        self.pupil_edge_softness_px = float(pupil_edge_softness_px)
        if not (0.0 < self.pupil_radius_fraction <= 1.0):
            raise ValueError("pupil_radius_fraction must be in (0, 1]")
        if self.pupil_edge_softness_px < 0.0:
            raise ValueError("pupil_edge_softness_px must be >= 0")

        dy = int(self.fft_shape[0] - self.slm_shape[0])
        dx = int(self.fft_shape[1] - self.slm_shape[1])
        if (dy % 2) != 0 or (dx % 2) != 0:
            raise ValueError(
                "Zero-padding leads to non-integer centering; "
                f"fft_shape={self.fft_shape}, slm_shape={self.slm_shape}. "
                "Choose a padding factor / SLM shape with even (fft_shape - slm_shape) in both axes."
            )

        # xy elementary phase
        self.micron_to_step_per_pixel_xy = (
            2 * np.pi / wavelength * (magnification / focal_length) * pixel_size
        )
        # z elementary phase
        self.micron_to_step_per_pixel_z = (
            np.pi / wavelength * (magnification * pixel_size / focal_length) ** 2
        )

        # Crop indices for SLM region
        self.y0 = (self.fft_shape[0] - self.slm_shape[0]) // 2
        self.y1 = self.y0 + self.slm_shape[0]
        self.x0 = (self.fft_shape[1] - self.slm_shape[1]) // 2
        self.x1 = self.x0 + self.slm_shape[1]

        if int(wgs_n_iter) <= 0:
            raise ValueError("wgs_n_iter must be positive")

        # get hologram
        self.hologram = self.WGS(
            tweezer_site_pos, n_iter=int(wgs_n_iter), verbose=bool(wgs_verbose)
        )

    @staticmethod
    def _circular_apodization_mask(
        h: int,
        w: int,
        *,
        radius_fraction: float = 1.0,
        edge_softness_px: float = 0.0,
        dtype: Any = cp.float32,
    ) -> cp.ndarray:
        """Create a circular aperture mask with optional cosine roll-off.

        This is a *pupil-plane* (SLM-plane) band-limiting / apodization tool.
        - radius_fraction=1.0 uses the largest circle that fits in the grid.
        - edge_softness_px>0 applies a raised-cosine roll-off over that many pixels.

        Notes
        -----
        This reduces high spatial frequencies (effective NA), which can reduce FFT wrap-around
        artifacts at the cost of a wider PSF and potentially lower peak efficiency.
        """
        h_i = int(h)
        w_i = int(w)
        if h_i <= 0 or w_i <= 0:
            raise ValueError("h and w must be positive")

        rf = float(radius_fraction)
        if not (0.0 < rf <= 1.0):
            raise ValueError("radius_fraction must be in (0, 1]")
        soft = float(edge_softness_px)
        if soft < 0.0:
            raise ValueError("edge_softness_px must be >= 0")

        cy = (h_i - 1) / 2.0
        cx = (w_i - 1) / 2.0
        yy, xx = cp.meshgrid(
            cp.arange(h_i, dtype=cp.float32),
            cp.arange(w_i, dtype=cp.float32),
            indexing="ij",
        )
        yy = yy - cp.float32(cy)
        xx = xx - cp.float32(cx)
        r = cp.sqrt(xx * xx + yy * yy)

        r_max = cp.float32(rf * 0.5 * min(h_i, w_i))
        if soft == 0.0:
            return (r <= r_max).astype(dtype, copy=False)

        soft_f = cp.float32(soft)
        r0 = r_max - soft_f

        inside = r <= r0
        outside = r >= r_max
        # Raised-cosine transition for r in (r0, r_max)
        t = (r - r0) / (soft_f + cp.float32(1e-12))
        roll = 0.5 * (1.0 + cp.cos(cp.pi * t))

        mask = cp.where(inside, 1.0, cp.where(outside, 0.0, roll))
        return mask.astype(dtype, copy=False)

    @staticmethod
    def zero_padding(input_array: cp.ndarray, padding_factor: int) -> cp.ndarray:
        """Zero-pad a 2D array by a given padding factor using CuPy.

        Parameters
        ----------
        input_array : cp.ndarray
            2D input array to be zero-padded.
            The shape of the input array should be (slm_h, slm_w).
        padding_factor : int
            Factor by which to increase the size of the array.
            This should be a positive integer (e.g., 1, 2, 4, ..., 2^{b - 1}), where b is the bit resolution of the SLM.

        Returns
        -------
        cp.ndarray
            Zero-padded 2D array.
            The shape of the output array will be (slm_h * padding_factor, slm_w * padding_factor).
        """
        if not isinstance(input_array, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if input_array.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        original_shape = input_array.shape
        new_shape = (
            original_shape[0] * padding_factor,
            original_shape[1] * padding_factor,
        )
        padded_array = cp.zeros(new_shape, dtype=input_array.dtype)

        start_row = (new_shape[0] - original_shape[0]) // 2
        start_col = (new_shape[1] - original_shape[1]) // 2

        padded_array[
            start_row : start_row + original_shape[0],
            start_col : start_col + original_shape[1],
        ] = input_array

        return padded_array

    def hologram_to_field(
        self,
        hologram: cp.ndarray,
    ) -> cp.ndarray:
        """Compute the Fourier transform of a hologram using CuPy.

        This converts a hologram displayed on an SLM to the electric field at the focal plane.

        Parameters
        ----------
        hologram : cp.ndarray, shape (M, N), cp.float32
            2D array representing the hologram.
            M = slm_height
            N = slm_width

        Returns
        -------
        cp.ndarray, shape (M, N), cp.complex64
            Optical field at the focal plane.
        """
        if not isinstance(hologram, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if hologram.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        slm_h, slm_w = int(self.slm_shape[0]), int(self.slm_shape[1])
        if hologram.shape != (slm_h, slm_w):
            raise ValueError(
                f"hologram must have shape {self.slm_shape}, got {tuple(hologram.shape)}"
            )

        # Gaussian amplitude on the SLM region only; padded region amplitude = 0.
        amp_slm = get_gaussian_amp_l2(slm_h, slm_w)
        if (self.pupil_radius_fraction < 1.0) or (self.pupil_edge_softness_px > 0.0):
            apod = self._circular_apodization_mask(
                slm_h,
                slm_w,
                radius_fraction=self.pupil_radius_fraction,
                edge_softness_px=self.pupil_edge_softness_px,
            )
            amp_slm = (amp_slm * apod).astype(cp.float32, copy=False)
        amp_pad = self.zero_padding(amp_slm, self.zero_padding_factor)

        # Pad phase onto the FFT grid so phase/amp shapes match for fused cis().
        phase_slm_f32 = hologram.astype(cp.float32, copy=False)
        phase_pad = self.zero_padding(phase_slm_f32, self.zero_padding_factor)

        pupil_center = cis(phase_pad, amp_pad)

        field = cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(pupil_center)))

        return field

    def field_to_amplitude(self, field: cp.ndarray) -> cp.ndarray:
        """Compute the the field amplitude from an optical field using CuPy.

        Parameters
        ----------
        field : cp.ndarray, shape (M, N), cp.complex64
            2D array representing the optical field.
            M and N should match the FFT shape used in `hologram_to_field()`.

        Returns
        -------
        cp.ndarray, shape (M, N), cp.float32
            Amplitude of the optical field.
        """
        if not isinstance(field, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if field.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        amplitude = cp.abs(field)
        return amplitude

    def field_to_optical_phase(self, field: cp.ndarray) -> cp.ndarray:
        """Compute the optical phase from an optical field using CuPy.

        Parameters
        ----------
        field : cp.ndarray, shape (M, N), cp.complex64
            2D array representing the optical field.
            M and N should match the FFT shape used in `hologram_to_field()`.

        Returns
        -------
        cp.ndarray, shape (M, N), cp.float32
            Optical phase of the optical field.
        """
        if not isinstance(field, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if field.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        ophase = (cp.angle(field) + 2 * cp.pi) % (2 * cp.pi)  # Wrap to [0, 2π)
        return ophase

    def convert_SpotPos_to_grid(
        self,
        spot_pos_list: cp.ndarray,
    ) -> cp.ndarray:
        """Convert spot position list to SLM grid coordinates using CuPy.

        Parameters
        ----------
        spot_pos_list : np.ndarray, shape (N, 4)
            List of spot positions in meters.
            N is the number of spots, and each row should have the format [site_id, x_i, y_i, z_i].

        Returns
        -------
        cp.ndarray, shape (N, 3)
            Spot positions in SLM grid coordinates.
            Each row has the format [site_id, h_idx, w_idx],
            where h_idx and w_idx are integers representing the grid indices on the FFT plane
            corresponding to the spot positions.
        """
        comp_zone_size_h = self.slm_shape[0] * self.zero_padding_factor
        comp_zone_size_w = self.slm_shape[1] * self.zero_padding_factor

        phase_diff_factor = (self.phaseMaxValue_int - 1) / self.phaseMaxValue_int

        unit_in_meters_per_pixel_w = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_w)
            * phase_diff_factor
        )
        unit_in_meters_per_pixel_h = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_h)
            * phase_diff_factor
        )

        n = int(spot_pos_list.shape[0])
        out = cp.empty((n, 3), dtype=cp.int32)
        oob_flag = cp.zeros((1,), dtype=cp.int32)

        _spotpos_to_grid_out_f32(
            spot_pos_list[:, 0],
            spot_pos_list[:, 1],
            spot_pos_list[:, 2],
            cp.float32(unit_in_meters_per_pixel_w),
            cp.float32(unit_in_meters_per_pixel_h),
            cp.float32(comp_zone_size_w / 2),
            cp.float32(comp_zone_size_h / 2),
            np.int32(comp_zone_size_w),
            np.int32(comp_zone_size_h),
            out,
            oob_flag,
        )

        if int(oob_flag[0].get()) != 0:
            raise ValueError("Some positions are out of SLM grid range.")

        return out

    def WGS(
        self,
        spot_pos_list: np.ndarray,
        *,
        n_iter: int = 30,
        verbose: bool = True,
    ) -> cp.ndarray:
        """Compute the hologram for the given spot positions using FFT.

        This function follows the standard wavefront synthesis procedure:
        1) Convert spot positions to FFT grid coordinates.
        2) Calculate Aexp(i*delta + i*phi) on the slm grid,
            where delta is the phase shift due to position and phi is the initial phase (can be random or zero).
        3) perform FFT to get the field at the focal plane, and record the intensity and optical phase at the spot positions.
        4) update the intensity at the spot positions to the target intensity (e.g. uniform), while keeping the optical phase unchanged.
        5) perform iFFT to get the new hologram pattern on the SLM plane.
        6) Repeat (3)-(5) until convergence or for a fixed number of iterations.

        Parameters
        ----------
        spot_pos_list : np.ndarray, shape (N, 4)
            List of spot positions in meters.
            N is the number of spots, and each row should have the format [site_id, x_i, y_i, z_i].

        n_iter : int, optional
            Number of GS/WGS iterations to run.
        verbose : bool, optional
            If True, prints/records iteration diagnostics.

        Returns
        -------
        cp.ndarray, shape (M, N), cp.float32
            2D array representing the hologram.
            M = slm_height
            N = slm_width
        """
        # Convert spot positions to FFT grid coordinates (GPU)
        site_pos_cp = cp.asarray(spot_pos_list, dtype=cp.float32)
        site_grid_cp = self.convert_SpotPos_to_grid(site_pos_cp)

        # Trap pixel indices on the FFT plane
        h_trap = site_grid_cp[:, 1]
        w_trap = site_grid_cp[:, 2]

        H, W = self.fft_shape
        hw_sqrt = cp.sqrt(cp.float32(H * W))

        # Fixed pupil amplitude (Gaussian on SLM region, zero outside)
        slm_h, slm_w = self.slm_shape
        amp_slm = get_gaussian_amp_l2(int(slm_h), int(slm_w))
        if (self.pupil_radius_fraction < 1.0) or (self.pupil_edge_softness_px > 0.0):
            apod = self._circular_apodization_mask(
                int(slm_h),
                int(slm_w),
                radius_fraction=self.pupil_radius_fraction,
                edge_softness_px=self.pupil_edge_softness_px,
            )
            amp_slm = (amp_slm * apod).astype(cp.float32, copy=False)
        amp_pad = self.zero_padding(amp_slm, self.zero_padding_factor)

        # Initialize pupil phase (random on SLM region)
        phase0_slm = (
            cp.random.random((int(slm_h), int(slm_w))).astype(cp.float32) * 2 * cp.pi
        )
        phase0_pad = self.zero_padding(phase0_slm, self.zero_padding_factor)
        pupil = cis(phase0_pad, amp_pad)

        # Weighted GS loop on the FFT grid
        n_trap = int(site_grid_cp.shape[0])
        weight = cp.ones((n_trap,), dtype=cp.float32)

        # Build a small ROI (Gaussian spot) around each trap pixel.
        # This makes the focus-plane constraint physically achievable (spots have finite width)
        # and makes efficiency meaningful as “power captured in ROIs”.
        spot_sigma_px = cp.float32(1.0)
        spot_radius_px = int(3)  # ~3*sigma support
        yy, xx = cp.meshgrid(
            cp.arange(-spot_radius_px, spot_radius_px + 1, dtype=cp.float32),
            cp.arange(-spot_radius_px, spot_radius_px + 1, dtype=cp.float32),
            indexing="ij",
        )
        spot_patch = cp.exp(
            -(xx * xx + yy * yy) / (2 * spot_sigma_px * spot_sigma_px)
        ).astype(cp.float32, copy=False)

        # ROI mask for efficiency calculation (union of all patches)
        roi_mask = cp.zeros((int(H), int(W)), dtype=cp.bool_)
        for t in range(n_trap):
            ht = int(h_trap[t].item())
            wt = int(w_trap[t].item())
            h0 = max(0, ht - spot_radius_px)
            h1 = min(int(H), ht + spot_radius_px + 1)
            w0 = max(0, wt - spot_radius_px)
            w1 = min(int(W), wt + spot_radius_px + 1)
            ph0 = h0 - (ht - spot_radius_px)
            ph1 = ph0 + (h1 - h0)
            pw0 = w0 - (wt - spot_radius_px)
            pw1 = pw0 + (w1 - w0)
            roi_mask[h0:h1, w0:w1] |= spot_patch[ph0:ph1, pw0:pw1] > 0

        if int(n_iter) <= 0:
            raise ValueError("n_iter must be positive")

        for it in range(int(n_iter)):
            # Forward propagation
            field = cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(pupil)))

            trap_field = field[h_trap, w_trap]
            trap_amp = cp.abs(trap_field) / hw_sqrt

            # Metrics (ROI-integrated)
            plane_intensity = (cp.abs(field) / hw_sqrt) ** 2
            total_power = cp.sum(plane_intensity)
            roi_power = cp.sum(plane_intensity[roi_mask])
            efficiency = roi_power / (total_power + cp.float32(1e-12))

            # Per-trap ROI power for uniformity
            per_trap_power = cp.empty((n_trap,), dtype=cp.float32)
            for t in range(n_trap):
                ht = int(h_trap[t].item())
                wt = int(w_trap[t].item())
                h0 = max(0, ht - spot_radius_px)
                h1 = min(int(H), ht + spot_radius_px + 1)
                w0 = max(0, wt - spot_radius_px)
                w1 = min(int(W), wt + spot_radius_px + 1)
                per_trap_power[t] = cp.sum(plane_intensity[h0:h1, w0:w1])

            uniformity = cp.std(per_trap_power) / (
                cp.mean(per_trap_power) + cp.float32(1e-12)
            )

            # Update weights to equalize ROI power across traps.
            # Since power ~ amplitude^2, use sqrt(power) as the correction scale.
            per_trap_amp_eff = cp.sqrt(per_trap_power + cp.float32(1e-18))
            rel_dev = per_trap_amp_eff / (cp.mean(per_trap_amp_eff) + cp.float32(1e-12))
            weight *= 1.0 / rel_dev

            # Enforce desired amplitudes on the focal plane within ROIs.
            # Target amplitude is a sum of small Gaussian spots, scaled by per-trap weights.
            weight_norm = weight / (cp.mean(weight) + cp.float32(1e-12))
            desired_amp_trap = weight_norm / cp.sqrt(
                cp.sum(weight_norm * weight_norm) + cp.float32(1e-12)
            )

            target_amp = cp.zeros((int(H), int(W)), dtype=cp.float32)
            for t in range(n_trap):
                ht = int(h_trap[t].item())
                wt = int(w_trap[t].item())
                h0 = max(0, ht - spot_radius_px)
                h1 = min(int(H), ht + spot_radius_px + 1)
                w0 = max(0, wt - spot_radius_px)
                w1 = min(int(W), wt + spot_radius_px + 1)
                ph0 = h0 - (ht - spot_radius_px)
                ph1 = ph0 + (h1 - h0)
                pw0 = w0 - (wt - spot_radius_px)
                pw1 = pw0 + (w1 - w0)
                target_amp[h0:h1, w0:w1] += (
                    desired_amp_trap[t] * spot_patch[ph0:ph1, pw0:pw1]
                )

            # Normalize target so sum(target_amp**2) == 1
            target_amp /= cp.sqrt(cp.sum(target_amp * target_amp) + cp.float32(1e-12))
            field = target_amp * hw_sqrt * cp.exp(1j * cp.angle(field))

            # Back propagation
            pupil_est = cp.fft.fftshift(cp.fft.ifft2(cp.fft.ifftshift(field)))

            # Enforce known pupil amplitude
            pupil = cis(cp.angle(pupil_est).astype(cp.float32, copy=False), amp_pad)

            if verbose:
                print(
                    f"Iteration {it+1}/{int(n_iter)} ================================="
                )
                print(f"efficiency: {efficiency * 100} %")
                print(f"uniformity: {uniformity * 100} %")

        # Extract SLM phase region and wrap to [0, 2π)
        phase_pad = cp.angle(pupil)
        phase_slm = phase_pad[self.y0 : self.y1, self.x0 : self.x1]
        phase_slm = cp.mod(phase_slm + 2 * cp.pi, 2 * cp.pi).astype(
            cp.float32, copy=False
        )
        return cp.asnumpy(phase_slm)


class PreparationForFFT:
    """Prepare inputs for `LinearInterpolationHologramGenerator`.

    This class bundles the common "one-time" preprocessing steps:
    - convert spot positions (meters) to FFT-grid indices via `convert_SpotPos_to_grid`
    - zero-pad the initial/final SLM holograms via `zero_padding`
    - compute FFT-plane fields via `hologram_to_field`
    - extract optical phases at the spot locations

    Parameters
    ----------
    initial_spot_pos: np.ndarray
        Initial tweezer site positions in meters, as 2D arrays of shape (N, 4).
        each row is [site_id, x_pos_m, y_pos_m, z_pos_m], where site_id is an integer and
        x_pos_m, y_pos_m, z_pos_m are floats representing the position in meters.
        (dtype can be any numeric type convertible to float32).
    final_spot_pos: np.ndarray
        Final tweezer site positions in the same format as `initial_spot_pos`.

    zero_padding_factor: int
         Integer factor by which to zero-pad the SLM holograms before FFT.
         The FFT grid will be (slm_h*zero_padding_factor, slm_w*zero_padding_factor).
         Must be positive. A common choice is 2 (pad to double size),
         but you can adjust based on the tradeoff between accuracy and GPU memory usage.
         This value should be 1, 2, 4, ..., (phaseMaxValue_int+1)/2.
    wavelength: float
        Wavelength of the light in meters (e.g. 780e-9 for 780 nm).
    focal_length: float
        Focal length of the objective lens in meters (e.g. 0.020 for 20 mm).
    magnification: float
        Magnification factor of the 4f system from SLM to atoms (e.g. 5/3)..
    pixel_size: float
        Pixel size of the SLM in meters (e.g. 12.5e-6 for 12.5 μm).
    phase_max_value: int
        Maximum value of SLM phase (e.g. 255 for 8-bit SLM).


    initial_hologram: cp.ndarray
        Initial SLM phase pattern as a 2D array of shape (slm_h, slm_w), in radians, range [0, 2π) or [-π, π).]
    final_hologram: cp.ndarray
        Final SLM phase pattern in the same format as `initial_hologram`.

    Attributes
    ----------
    atom_grid_init, atom_grid_final:
        cp.ndarray, shape (N, 3) with [[site_id, h_idx, w_idx], ...] on the FFT grid.
    phase_grid_init, phase_grid_final:
        cp.ndarray, shape (N,), float32.
        Optical phase sampled on the FFT plane at the corresponding site positions.
        Values are wrapped to [0, 2π).
    fft_shape:
        Tuple (H, W) of the zero-padded FFT grid shape.
    slm_shape:
        Tuple (slm_h, slm_w) of the original SLM hologram shape.
    """

    def __init__(
        self,
        initial_spot_pos: np.ndarray,
        final_spot_pos: np.ndarray,
        zero_padding_factor: int,
        wavelength: float,
        focal_length: float,
        magnification: float,
        pixel_size: float,
        phase_max_value: int,
        initial_hologram: cp.ndarray,
        final_hologram: cp.ndarray,
    ) -> None:
        """Prepare FFT-grid data for interpolated hologram computation.

        Parameters
        ----------
        initial_spot_pos : np.ndarray
            Initial spot positions (shape (N, 4)), in meters.
        final_spot_pos : np.ndarray
            Final spot positions (shape (M, 4)), in meters.
        zero_padding_factor : int
            Zero-padding factor for the FFT grid.
        wavelength : float
            Wavelength in meters.
        focal_length : float
            Focal length in meters.
        magnification : float
            Magnification from SLM plane to atom plane.
        pixel_size : float
            SLM pixel size in meters.
        phase_max_value : int
            Maximum value of SLM phase (e.g. 255 for 8-bit SLM).
        initial_hologram : cp.ndarray
            Initial SLM phase pattern as a 2D array.
        final_hologram : cp.ndarray
            Final SLM phase pattern as a 2D array.
        """
        initial_spot_pos = np.asarray(initial_spot_pos)
        final_spot_pos = np.asarray(final_spot_pos)

        if initial_spot_pos.ndim != 2 or initial_spot_pos.shape[1] < 3:
            raise ValueError("initial_spot_pos must have shape (N, >=3)")
        if final_spot_pos.ndim != 2 or final_spot_pos.shape[1] < 3:
            raise ValueError("final_spot_pos must have shape (N, >=3)")
        if initial_hologram.ndim != 2 or final_hologram.ndim != 2:
            raise ValueError("initial_hologram/final_hologram must be 2D")
        if initial_hologram.shape != final_hologram.shape:
            raise ValueError(
                "initial_hologram and final_hologram must have the same shape"
            )
        if int(zero_padding_factor) <= 0:
            raise ValueError("zero_padding_factor must be positive")

        # Constants for coordinate conversions
        self.zero_padding_factor = int(zero_padding_factor)
        self.wavelength = float(wavelength)
        self.focal_length = float(focal_length)
        self.magnification = float(magnification)
        self.pixel_size = float(pixel_size)
        self.phaseMaxValue_int = int(phase_max_value)

        slm_h, slm_w = int(initial_hologram.shape[0]), int(initial_hologram.shape[1])
        self.slm_shape = (slm_h, slm_w)

        comp_zone_size_h = self.slm_shape[0] * self.zero_padding_factor
        comp_zone_size_w = self.slm_shape[1] * self.zero_padding_factor
        phase_diff_factor = (self.phaseMaxValue_int - 1) / self.phaseMaxValue_int
        self.unit_in_meters_per_pixel_w = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_w)
            * phase_diff_factor
        )
        self.unit_in_meters_per_pixel_h = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_h)
            * phase_diff_factor
        )

        # Convert spot positions to FFT-grid indices (GPU), then bring back to NumPy.
        init_sp_cp = cp.asarray(initial_spot_pos, dtype=cp.float32)
        fin_sp_cp = cp.asarray(final_spot_pos, dtype=cp.float32)
        self.atom_grid_init_cp = self.convert_SpotPos_to_grid(init_sp_cp)
        self.atom_grid_final_cp = self.convert_SpotPos_to_grid(fin_sp_cp)

        # Zero-pad holograms on GPU
        init_holo_cp = cp.asarray(initial_hologram, dtype=cp.float32)
        fin_holo_cp = cp.asarray(final_hologram, dtype=cp.float32)
        init_holo_pad = self.zero_padding(init_holo_cp, self.zero_padding_factor)
        fin_holo_pad = self.zero_padding(fin_holo_cp, self.zero_padding_factor)
        self.fft_shape = (int(init_holo_pad.shape[0]), int(init_holo_pad.shape[1]))

        # Compute FFT-plane field and phase grids
        self.field_init = self.hologram_to_field(init_holo_pad)
        self.field_fin = self.hologram_to_field(fin_holo_pad)
        self.ophase_init_grid = self.field_to_optical_phase(self.field_init)
        self.ophase_fin_grid = self.field_to_optical_phase(self.field_fin)
        self.amp_init_grid = self.field_to_amplitude(self.field_init)
        self.amp_fin_grid = self.field_to_amplitude(self.field_fin)

        # Extract phase at site indices; wrap to [0, 2π)
        h0 = self.atom_grid_init_cp[:, 1]
        w0 = self.atom_grid_init_cp[:, 2]
        h1 = self.atom_grid_final_cp[:, 1]
        w1 = self.atom_grid_final_cp[:, 2]

        self.ophase_init_sites = self.ophase_init_grid[h0, w0]
        self.ophase_fin_sites = self.ophase_fin_grid[h1, w1]
        self.amp_init_sites = self.amp_init_grid[h0, w0]
        self.amp_fin_sites = self.amp_fin_grid[h1, w1]

    @staticmethod
    def zero_padding(input_array: cp.ndarray, padding_factor: int) -> cp.ndarray:
        """Zero-pad a 2D array by a given padding factor using CuPy.

        Parameters
        ----------
        input_array : cp.ndarray
            2D input array to be zero-padded.
            The shape of the input array should be (slm_h, slm_w).
        padding_factor : int
            Factor by which to increase the size of the array.
            This should be a positive integer (e.g., 1, 2, 4, ..., 2^{b - 1}), where b is the bit resolution of the SLM.

        Returns
        -------
        cp.ndarray
            Zero-padded 2D array.
            The shape of the output array will be (slm_h * padding_factor, slm_w * padding_factor).
        """
        if not isinstance(input_array, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if input_array.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        original_shape = input_array.shape
        new_shape = (
            original_shape[0] * padding_factor,
            original_shape[1] * padding_factor,
        )
        padded_array = cp.zeros(new_shape, dtype=input_array.dtype)

        start_row = (new_shape[0] - original_shape[0]) // 2
        start_col = (new_shape[1] - original_shape[1]) // 2

        padded_array[
            start_row : start_row + original_shape[0],
            start_col : start_col + original_shape[1],
        ] = input_array

        return padded_array

    def hologram_to_field(
        self,
        hologram: cp.ndarray,
    ) -> cp.ndarray:
        """Compute the Fourier transform of a hologram using CuPy.

        This converts a hologram displayed on an SLM to the electric field at the focal plane.

        Parameters
        ----------
        hologram : cp.ndarray, shape (M, N), cp.float32
            2D array representing the hologram.
            M = slm_height * zero_padding_factor
            N = slm_width * zero_padding_factor

        Returns
        -------
        cp.ndarray, shape (M, N), cp.complex64
            Optical field at the focal plane.
        """
        if not isinstance(hologram, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if hologram.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        M, N = hologram.shape
        slm_h, slm_w = int(self.slm_shape[0]), int(self.slm_shape[1])
        if slm_h <= 0 or slm_w <= 0:
            raise ValueError("slm_shape must be positive")
        if slm_h > M or slm_w > N:
            raise ValueError(
                f"slm_shape={self.slm_shape} cannot be larger than hologram shape={(M, N)}"
            )

        # Gaussian amplitude on the SLM region only; padded region amplitude = 0.
        # Cached per slm_shape to avoid re-allocating arange/exp/sum every call.
        amp = get_gaussian_amp_l2(slm_h, slm_w)
        amp = self.zero_padding(amp, self.zero_padding_factor)

        # Build complex field on padded grid: only central SLM area is non-zero
        phase_slm_f32 = hologram.astype(cp.float32, copy=False)
        # One kernel: write amp*exp(1j*phase) directly into the center region.
        pupil_center = cis(phase_slm_f32, amp)

        field = cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(pupil_center)))

        return field

    def field_to_amplitude(self, field: cp.ndarray) -> cp.ndarray:
        """Compute the the field amplitude from an optical field using CuPy.

        Parameters
        ----------
        field : cp.ndarray, shape (M, N), cp.complex64
            2D array representing the optical field.
            M and N should match the FFT shape used in `hologram_to_field()`.

        Returns
        -------
        cp.ndarray, shape (M, N), cp.float32
            Amplitude of the optical field.
        """
        if not isinstance(field, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if field.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        amplitude = cp.abs(field)
        return amplitude

    def field_to_optical_phase(self, field: cp.ndarray) -> cp.ndarray:
        """Compute the optical phase from an optical field using CuPy.

        Parameters
        ----------
        field : cp.ndarray, shape (M, N), cp.complex64
            2D array representing the optical field.
            M and N should match the FFT shape used in `hologram_to_field()`.

        Returns
        -------
        cp.ndarray, shape (M, N), cp.float32
            Optical phase of the optical field.
        """
        if not isinstance(field, cp.ndarray):
            raise ValueError("Input must be a CuPy array.")
        if field.ndim != 2:
            raise ValueError("Input array must be 2-dimensional.")

        ophase = (cp.angle(field) + 2 * cp.pi) % (2 * cp.pi)  # Wrap to [0, 2π)
        return ophase

    def convert_SpotPos_to_grid(
        self,
        spot_pos_list: cp.ndarray,
    ) -> cp.ndarray:
        """Convert spot position list to SLM grid coordinates using CuPy.

        Parameters
        ----------
        spot_pos_list : np.ndarray, shape (N, 4)
            List of spot positions in meters.
            N is the number of spots, and each row should have the format [site_id, x_i, y_i, z_i].

        Returns
        -------
        cp.ndarray, shape (N, 3)
            Spot positions in SLM grid coordinates.
            Each row has the format [site_id, h_idx, w_idx],
            where h_idx and w_idx are integers representing the grid indices on the FFT plane
            corresponding to the spot positions.
        """
        comp_zone_size_h = self.slm_shape[0] * self.zero_padding_factor
        comp_zone_size_w = self.slm_shape[1] * self.zero_padding_factor

        phase_diff_factor = (self.phaseMaxValue_int - 1) / self.phaseMaxValue_int

        unit_in_meters_per_pixel_w = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_w)
            * phase_diff_factor
        )
        unit_in_meters_per_pixel_h = (
            (self.wavelength * self.focal_length)
            / (self.magnification * self.pixel_size * comp_zone_size_h)
            * phase_diff_factor
        )

        n = int(spot_pos_list.shape[0])
        out = cp.empty((n, 3), dtype=cp.int32)
        oob_flag = cp.zeros((1,), dtype=cp.int32)

        _spotpos_to_grid_out_f32(
            spot_pos_list[:, 0],
            spot_pos_list[:, 1],
            spot_pos_list[:, 2],
            cp.float32(unit_in_meters_per_pixel_w),
            cp.float32(unit_in_meters_per_pixel_h),
            cp.float32(comp_zone_size_w / 2),
            cp.float32(comp_zone_size_h / 2),
            np.int32(comp_zone_size_w),
            np.int32(comp_zone_size_h),
            out,
            oob_flag,
        )

        if int(oob_flag[0].get()) != 0:
            raise ValueError("Some positions are out of SLM grid range.")

        return out


class RearrangeHologramGenerator:
    """Reusable generator for interpolated holograms.

    Use this when you need to compute interpolated holograms many times with the
    same static inputs (atom grids, phase grids, FFT/SLM shapes), but different
    `pairs`.

    Why this is faster
    -------------------
    The dominant cost per frame is the iFFT (cuFFT), which cannot be removed.
    However, when you call interpolation repeatedly, a lot of overhead can come
    from repeatedly allocating/initializing large (H,W) arrays and generating
    random background phases. This class:
    - precomputes a unit-magnitude random complex background pattern on GPU once
    - reuses GPU buffers across calls
    - only performs pair-dependent gathers/transfers each call
    """

    def __init__(
        self,
        FFT_preparation: PreparationForFFT,
        background_seed: int | None = None,
        *,
        base_phase_slm: cp.ndarray | np.ndarray | None = None,
        pupil_area_slm: cp.ndarray | np.ndarray | None = None,
        phase_max_value: int | None = None,
        quantize_to_uint8: bool = False,
    ) -> None:
        """Initialize the reusable interpolated-hologram generator.

        Parameters
        ----------
        FFT_preparation : PreparationForFFT
            Precomputed FFT-grid quantities (atom grids, phase grids, shapes).
        background_seed : int | None, optional
            Seed for the random background phase. If None, uses CuPy's current RNG state.
        base_phase_slm : cp.ndarray | np.ndarray | None, optional
            Precomputed *static* phase on the SLM region in radians, shape
            ``(slm_h, slm_w)``. If provided, this is added to each generated pattern phase
            on GPU before optional quantization.
        pupil_area_slm : cp.ndarray | np.ndarray | None, optional
            Boolean pupil mask on the SLM region, shape ``(slm_h, slm_w)``. If provided,
            each generated pattern phase is multiplied by this mask on GPU before adding
            ``base_phase_slm`` (i.e., outside-pupil pixels are forced to zero pattern).
        phase_max_value : int | None, optional
            The maximum phase value used by the SLM byte encoding. Required when
            ``quantize_to_uint8=True``.
        quantize_to_uint8 : bool, optional
            If True, compose (pupil-masked pattern + base) and return per-frame holograms
            already quantized to ``uint8`` on GPU. This avoids per-frame CPU-side phase
            composition and conversion.
        """
        self.atom_grid_init = cp.asarray(FFT_preparation.atom_grid_init_cp)
        self.atom_grid_final = cp.asarray(FFT_preparation.atom_grid_final_cp)
        self.ophase_grid_init = cp.asarray(FFT_preparation.ophase_init_sites)
        self.ophase_grid_final = cp.asarray(FFT_preparation.ophase_fin_sites)
        self.amp_grid_init = cp.asarray(FFT_preparation.amp_init_sites)
        self.amp_grid_final = cp.asarray(FFT_preparation.amp_fin_sites)

        if self.atom_grid_init.ndim != 2 or self.atom_grid_init.shape[1] != 3:
            raise ValueError("atom_grid_init must have shape (N, 3)")
        if self.atom_grid_final.ndim != 2 or self.atom_grid_final.shape[1] != 3:
            raise ValueError("atom_grid_final must have shape (M, 3)")
        if self.ophase_grid_init.ndim != 1 or self.ophase_grid_final.ndim != 1:
            raise ValueError("ophase_grid_init/final must be 1D arrays")
        if self.ophase_grid_init.shape[0] != self.atom_grid_init.shape[0]:
            raise ValueError("ophase_grid_init length must match atom_grid_init")
        if self.ophase_grid_final.shape[0] != self.atom_grid_final.shape[0]:
            raise ValueError("ophase_grid_final length must match atom_grid_final")
        if self.amp_grid_init.shape[0] != self.atom_grid_init.shape[0]:
            raise ValueError("amp_grid_init length must match atom_grid_init")
        if self.amp_grid_final.shape[0] != self.atom_grid_final.shape[0]:
            raise ValueError("amp_grid_final length must match atom_grid_final")

        self.H, self.W = int(FFT_preparation.fft_shape[0]), int(
            FFT_preparation.fft_shape[1]
        )
        if self.H <= 0 or self.W <= 0:
            raise ValueError("fft_shape must be positive")

        self.slm_h, self.slm_w = int(FFT_preparation.slm_shape[0]), int(
            FFT_preparation.slm_shape[1]
        )
        if self.slm_h <= 0 or self.slm_w <= 0:
            raise ValueError("slm_shape must be positive")
        if self.slm_h > self.H or self.slm_w > self.W:
            raise ValueError("slm_shape cannot be larger than fft_shape")

        self.num_initial_spots = int(self.atom_grid_init.shape[0])
        if self.num_initial_spots <= 0:
            raise ValueError("num_initial_spots must be positive")

        self.zp_factor = int(self.H / self.slm_h)

        # Crop indices for SLM region
        self.y0 = (self.H - self.slm_h) // 2
        self.y1 = self.y0 + self.slm_h
        self.x0 = (self.W - self.slm_w) // 2
        self.x1 = self.x0 + self.slm_w

        self.unit_in_meters_per_pixel_w = FFT_preparation.unit_in_meters_per_pixel_w
        self.unit_in_meters_per_pixel_h = FFT_preparation.unit_in_meters_per_pixel_h

        # Constants / buffers
        self._two_pi_f32 = cp.float32(2.0 * np.pi)
        self._weight_c64 = cp.complex64(np.sqrt(1.0 / float(self.num_initial_spots)))

        # Background is generated lazily on first use (only needed when num_of_rest>0).
        # This avoids allocating/generating a full-frame random background in the common
        # case where all sites move (pairs covers all sites => background weight == 0).
        self._background_seed = (
            int(background_seed) if background_seed is not None else None
        )
        self._rand_unit: cp.ndarray | None = None

        # Working field buffer reused across calls
        self._field = cp.empty((self.H, self.W), dtype=cp.complex64)

        self._base_phase_slm: cp.ndarray | None = None
        if base_phase_slm is not None:
            base_cp = cp.asarray(base_phase_slm, dtype=cp.float32)
            if base_cp.shape != (self.slm_h, self.slm_w):
                raise ValueError(
                    "base_phase_slm must have shape "
                    f"({self.slm_h}, {self.slm_w}), got {tuple(base_cp.shape)}"
                )
            self._base_phase_slm = base_cp

        self._pupil_area_f32: cp.ndarray | None = None
        if pupil_area_slm is not None:
            pupil_cp = cp.asarray(pupil_area_slm, dtype=cp.bool_)
            if pupil_cp.shape != (self.slm_h, self.slm_w):
                raise ValueError(
                    "pupil_area_slm must have shape "
                    f"({self.slm_h}, {self.slm_w}), got {tuple(pupil_cp.shape)}"
                )
            self._pupil_area_f32 = pupil_cp.astype(cp.float32, copy=False)

        self._phase_max_value: int | None = (
            int(phase_max_value) if phase_max_value is not None else None
        )
        self._quantize_to_uint8 = bool(quantize_to_uint8)
        if self._quantize_to_uint8 and self._phase_max_value is None:
            raise ValueError(
                "phase_max_value must be provided when quantize_to_uint8=True"
            )

    def _compose_total_phase_slm(self, pattern_phase_slm: cp.ndarray) -> cp.ndarray:
        phase = pattern_phase_slm
        if self._pupil_area_f32 is not None:
            phase = phase * self._pupil_area_f32
        if self._base_phase_slm is not None:
            phase = phase + self._base_phase_slm
        return phase

    def _quantize_phase_to_uint8(self, total_phase_slm: cp.ndarray) -> cp.ndarray:
        if self._phase_max_value is None:
            raise RuntimeError("phase_max_value is not configured")

        total = total_phase_slm.astype(cp.float32, copy=False)
        total = cp.mod(total, self._two_pi_f32)
        return (total * cp.float32(self._phase_max_value) / self._two_pi_f32).astype(
            cp.uint8, copy=False
        )

    def compose_total_uint8(self, pattern_phase_slm: cp.ndarray) -> cp.ndarray:
        """Compose (pattern + base) and quantize to uint8 on GPU.

        Parameters
        ----------
        pattern_phase_slm:
            SLM-region phase in radians, shape (slm_h, slm_w).

        Returns
        -------
        cp.ndarray
            Quantized uint8 phase image, shape (slm_h, slm_w).
        """
        total = self._compose_total_phase_slm(
            pattern_phase_slm.astype(cp.float32, copy=False)
        )
        return self._quantize_phase_to_uint8(total)

    def _ensure_rand_unit(self) -> cp.ndarray:
        """Ensure the cached unit-magnitude random background exists.

        Returns
        -------
        cp.ndarray
            Complex64 array of shape ``(H, W)`` with unit magnitude.
        """
        if self._rand_unit is None:
            if self._background_seed is not None:
                cp.random.seed(self._background_seed)
            phase = (
                cp.random.random((self.H, self.W), dtype=cp.float32) * self._two_pi_f32
            )
            self._rand_unit = cis(phase)  # complex64, |.| == 1
        return self._rand_unit

    def reset_background(self, *, seed: int | None = None) -> None:
        """Regenerate the random unit phasor background on GPU."""
        if seed is not None:
            self._background_seed = int(seed)
            cp.random.seed(self._background_seed)
        else:
            # Keep the previous stored seed (if any) but advance RNG state.
            # This matches typical expectations of "new random background".
            pass

        phase = cp.random.random((self.H, self.W), dtype=cp.float32) * self._two_pi_f32
        self._rand_unit = cis(phase)

    def _deduplicate_hw_last(
        self,
        h_idx: cp.ndarray,
        w_idx: cp.ndarray,
        phase: cp.ndarray,
        amp: cp.ndarray,
        width: int,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Deduplicate (h,w) indices, keeping the *last* occurrence.

        When using advanced indexing assignment like `field[h_idx, w_idx] = values`,
        duplicate indices can lead to undefined overwrite order and, more importantly
        can break the write-then-restore scheme (restoration may restore the wrong
        previous value). This helper converts to a unique set of indices.

        Note
        ----
        Duplicate indices usually mean that two (or more) atoms rounded onto the same
        FFT-grid pixel for this frame (a collision). This is typically undesired
        physically, but we do not raise here; we just make the update/restore stable.
        If you want to *detect* collisions for debugging, you can check e.g.
        `cp.unique(lin).size != lin.size` before deduplication.

        Parameters
        ----------
        h_idx, w_idx:
            int arrays of the same length.
        phase:
            float array of the same length (per-site phase).
        amp:
            float array of the same length (per-site amplitude).
        width:
            Grid width W used to map (h,w) -> linear index.

        Returns
        -------
        (h_u, w_u, phase_u, amp_u):
            Arrays with duplicates removed, corresponding to the last occurrence.
        """
        if h_idx.size == 0:
            return h_idx, w_idx, phase, amp
        # Linearize to enable uniqueness.
        lin = h_idx.astype(cp.int64, copy=False) * cp.int64(width) + w_idx.astype(
            cp.int64, copy=False
        )

        # Keep last occurrence by running unique on the reversed index list.
        lin_rev = lin[::-1]
        _, first_idx_rev = cp.unique(lin_rev, return_index=True)
        last_idx = (lin.size - 1) - first_idx_rev

        return h_idx[last_idx], w_idx[last_idx], phase[last_idx], amp[last_idx]

    def compute(
        self,
        pairs: np.ndarray,
        batch_transfer: bool = True,
    ) -> tuple[cp.ndarray | np.ndarray, int]:
        """Compute interpolated holograms for the given pairs.

        Parameters
        ----------
        pairs: np.ndarray, int
            Array of shape (M, 2) mapping init indices to final indices,
            where M is the number of moving sites, which corresponds to the number of the target sites.
        batch_transfer: bool
            Controls when GPU→CPU transfer happens for the output holograms.

            - If True (default): allocate an output buffer on GPU with shape
              (T, slm_h, slm_w), write each frame into it, and transfer once at
              the end. Usually faster.
            - If False: transfer each frame to CPU immediately. Uses less GPU
              memory for output buffering but is usually slower.

        Returns
        -------
        holograms:
            Stacked CuPy array of intermediate holograms with shape
            (T, slm_h, slm_w), where T = n_steps.
            Endpoints (initial/final) are not included.
            if quantize_to_uint8=True, dtype is uint8 and values are in [0, phase_max_value].
            if quantize_to_uint8=False, dtype is float32 and values are in radians [0, 2π).
            if _base_phase_slm or _pupil_area_f32 is set, the returned pattern is already composed with those.
        n_steps:
            Number of steps used for the interpolation.
            This is determined by the maximum displacement among the pairs and can be zero (if all pairs are very close).
            This nstep does not include the endpoints,
            so the total number of frames for the full trajectory would be n_steps + 2 (including initial and final).
        """
        pairs = cp.asarray(pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("pairs must have shape (M, 2)")
        m = int(pairs.shape[0])
        if m == 0:
            return cp.empty((0, self.slm_h, self.slm_w), dtype=cp.float32), 0

        # Gather moving positions on host (cheap; m is typically small)
        atom_interest_hw = self.atom_grid_init[pairs[:, 0], 1:3].astype(
            cp.float32, copy=False
        )
        atom_target_hw = self.atom_grid_final[pairs[:, 1], 1:3].astype(
            cp.float32, copy=False
        )

        # Determine the number of interpolation steps based on the maximum displacement among the pairs.
        max_disp_h = float(
            cp.max(cp.abs(atom_target_hw[:, 0] - atom_interest_hw[:, 0]))
        )
        max_disp_w = float(
            cp.max(cp.abs(atom_target_hw[:, 1] - atom_interest_hw[:, 1]))
        )
        n_steps = (
            int(max(max_disp_h, max_disp_w)) - 1
        )  # -1 because endpoints are excluded
        if n_steps < 1:
            n_steps = 0

        # Phases at moving sites on host
        ophase_interest = self.ophase_grid_init[pairs[:, 0]].astype(
            cp.float32, copy=False
        )
        ophase_target = self.ophase_grid_final[pairs[:, 1]].astype(
            cp.float32, copy=False
        )

        # Record the maximum displacement and optical phase, which are used as monitoring in LabVIEW
        self._max_displacement = np.sqrt(
            (max_disp_h * self.unit_in_meters_per_pixel_h) ** 2
            + (max_disp_w * self.unit_in_meters_per_pixel_w) ** 2
        )

        # Electric amplitude at moving sites on host
        amp_interest = self.amp_grid_init[pairs[:, 0]].astype(cp.float32, copy=False)
        amp_target = self.amp_grid_final[pairs[:, 1]].astype(cp.float32, copy=False)
        total_int_interest = float(cp.sum(amp_interest**2))

        # Compute per-step increments for linear interpolation in complex field space.
        shift_per_step = (
            (ophase_target - ophase_interest + np.pi) % (2 * np.pi) - np.pi
        ) / float(n_steps)
        self._max_optical_phase = float(cp.max(cp.abs(shift_per_step)) * n_steps)

        move_per_step = (atom_target_hw - atom_interest_hw) / float(n_steps)
        ampshift_per_step = (amp_target - amp_interest) / float(n_steps)
        total_intensityshift_per_step = float(
            (cp.sum(amp_target**2) - cp.sum(amp_interest**2)) / float(n_steps)
        )

        # Transfer small per-call arrays to GPU
        atom_interest_hw_cp = cp.asarray(atom_interest_hw, dtype=cp.float32)
        move_per_step_cp = cp.asarray(move_per_step, dtype=cp.float32)
        ophase_interest_cp = cp.asarray(ophase_interest, dtype=cp.float32)
        shift_per_step_cp = cp.asarray(shift_per_step, dtype=cp.float32)
        ampshift_per_step_cp = cp.asarray(ampshift_per_step, dtype=cp.float32)
        total_int_interest_cp = cp.float32(total_int_interest)
        total_intensityshift_per_step_cp = cp.float32(total_intensityshift_per_step)

        # Allocate output buffer on GPU or CPU depending on batch_transfer.
        n_out = n_steps
        out_dtype_cp = cp.uint8 if self._quantize_to_uint8 else cp.float32
        out_dtype_np = np.uint8 if self._quantize_to_uint8 else np.float32
        if batch_transfer:
            out_cp = cp.empty((n_out, self.slm_h, self.slm_w), dtype=out_dtype_cp)
        else:
            out_np = np.empty((n_out, self.slm_h, self.slm_w), dtype=out_dtype_np)

        # Compute holograms for each step. For each step, we:
        # 1) update the field at the moving sites according to the interpolation
        # 2) compute the hologram via iFFT
        # 3) restore the field to the original state for the next step
        out_idx = 0
        for j in range(1, n_steps + 1):
            j_f = cp.float32(j)
            # Compute the new positions on the FFT grid for this step, rounding to nearest integer index.
            pos_hw_cp = cp.rint(atom_interest_hw_cp + j_f * move_per_step_cp).astype(
                cp.int32, copy=False
            )
            h_idx = pos_hw_cp[:, 0]
            w_idx = pos_hw_cp[:, 1]

            # Compute the new phases for this step.
            ophase_j_cp = ophase_interest_cp + j_f * shift_per_step_cp

            # Compute the new amplitudes for this step.
            amp_j_cp = amp_interest + j_f * ampshift_per_step_cp

            # Compute the new total intensity at the all moving sites for this step, and adjust the background weight accordingly.
            total_intensity_j_cp = (
                total_int_interest_cp + j_f * total_intensityshift_per_step_cp
            )

            # If rounding causes duplicate (h,w), write/restore can break.
            # Deduplicate to keep the in-place update stable.
            h_idx, w_idx, ophase_j_cp, amp_j_cp = self._deduplicate_hw_last(
                h_idx, w_idx, ophase_j_cp, amp_j_cp, self.W
            )

            # Calculate the background electric field. this computes the amplitude for each background pixel
            bg_weight = float(
                cp.sqrt(
                    (self.H * self.W - total_intensity_j_cp)
                    / float(self.H * self.W - int(m))
                )
            )
            background_weight_c64 = cp.complex64(bg_weight)
            # Initialize field = background_weight * rand_unit (no random generation here)
            cp.multiply(
                self._ensure_rand_unit(),
                background_weight_c64,
                out=self._field,
            )

            # Write the new values for the moving sites into the field, keeping the previous values for restoration later.
            prev_vals = self._field[h_idx, w_idx].copy()

            # The interpolated electric field at the moving sites.
            self._field[h_idx, w_idx] = cis(ophase_j_cp, amp_j_cp)

            # Compute the hologram via iFFT and take the phase at the center region.
            hologram_cp = cp.fft.fftshift(cp.fft.ifft2(cp.fft.ifftshift(self._field)))
            center = hologram_cp[self.y0 : self.y1, self.x0 : self.x1]
            holo = cp.angle(center).astype(cp.float32, copy=False)
            holo = holo + self._two_pi_f32 * (holo < 0)  # wrap to [0, 2π)

            if self._base_phase_slm is not None or self._pupil_area_f32 is not None:
                holo = self._compose_total_phase_slm(holo)

            if self._quantize_to_uint8:
                holo = self._quantize_phase_to_uint8(holo)

            # Write the result to the output buffer (GPU or CPU depending on batch_transfer).
            if batch_transfer:
                out_cp[out_idx, :, :] = holo
            else:
                out_np[out_idx, :, :] = cp.asnumpy(holo)

            self._field[h_idx, w_idx] = prev_vals
            out_idx += 1

        if batch_transfer:
            return out_cp, n_steps

        return out_np, n_steps
