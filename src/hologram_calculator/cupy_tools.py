import cupy as cp

# calculate cis(x) = cos(x) + 1j*sin(x) in one kernel,
# to avoid separate sin/cos calls in cis() which is a bottleneck in electric field calculation.
_cis_f32 = cp.ElementwiseKernel(
    "float32 x",
    "complex64 y",
    r"""
    float s, c;
    sincosf(x, &s, &c);          // 1 call for both sin/cos
    y = complex<float>(c, s);
    """,
    "cis_f32",
)

# Fused: out = amp * exp(1j*phase) (float32 -> complex64)
_cis_amp_f32 = cp.ElementwiseKernel(
    "float32 phase, float32 amp",
    "complex64 out",
    r"""
    float s, c;
    sincosf(phase, &s, &c);
    out = complex<float>(amp * c, amp * s);
    """,
    "cis_amp_f32",
)


def cis(
    optical_phase: cp.ndarray,
    amp: cp.ndarray | None = None,
) -> cp.ndarray:
    """Return amp * exp(1j*optical_phase) using sincos in one kernel.

    Parameters
    ----------
    optical_phase : cp.ndarray
        Array of phase values in radians (float32).
        Shape should be (shapey*zero_padding_factor, shapex*zero_padding_factor).
    amp : cp.ndarray, optional
        Array of amplitude values (float32). If not provided, default amplitude is 1.0.
        If provided, shape should be the same as optical_phase.

    Returns
    -------
    cp.ndarray
        Array of complex values (complex64) representing the complex exponential.
    """
    if amp is not None:
        return _cis_amp_f32(optical_phase, amp)

    return _cis_f32(optical_phase)


# Convert spot positions to grid indices, with out-of-bounds checking.
# This is used in the "field linear interpolation" method to determine which grid points contribute to each spot.
_spotpos_to_grid_out_f32 = cp.ElementwiseKernel(
    "float32 site, float32 x, float32 y, float32 unit_w, float32 unit_h, float32 off_w, float32 off_h, int32 max_w, int32 max_h",
    "raw int32 out, raw int32 oob_flag",
    r"""
    int w = (int)lrintf(x / unit_w + off_w);
    int h = (int)lrintf(y / unit_h + off_h);

    // out is a raw pointer; we write 3 int32 per input element i
    out[i * 3 + 0] = (int)site;
    out[i * 3 + 1] = h;
    out[i * 3 + 2] = w;

    // Set a single device-side flag if any element is out-of-bounds.
    // oob_flag is a pointer to a length-1 int32 on device.
    if ((w < 0) || (w >= max_w) || (h < 0) || (h >= max_h)) {
        atomicExch(&oob_flag[0], 1);
    }
    """,
    "spotpos_to_grid_out_f32",
)


# Cache for Gaussian amplitude arrays with L2 normalization.
# Keyed by (slm_h, slm_w, device_id) to ensure correctness across different SLM sizes and CUDA devices.
_gaussian_amp_l2_cache: dict[tuple[int, int, int], cp.ndarray] = {}


def get_gaussian_amp_l2(slm_h: int, slm_w: int) -> cp.ndarray:
    """Return cached Gaussian amplitude (float32) with L2 normalization.

    The returned array satisfies sum(amp**2) == 1 (within fp32 error).
    Cache key includes the active CUDA device id.

    The Gaussian is centered in the middle of the SLM,
    with a width that is half the smaller dimension of the SLM.

    Parameters
    ----------
    slm_h, slm_w: int
        Height and width of the SLM region.

    Returns
    -------
    cp.ndarray, float32, shape (slm_h, slm_w)
        2D array of shape (slm_h, slm_w) containing the Gaussian amplitude values.

    """
    dev_id = int(cp.cuda.runtime.getDevice())
    key = (int(slm_h), int(slm_w), dev_id)
    cached = _gaussian_amp_l2_cache.get(key)
    if cached is not None:
        return cached

    w = float(min(slm_h, slm_w) / 2.0)
    rr = (cp.arange(slm_h, dtype=cp.float32) - (slm_h - 1) * 0.5).reshape((-1, 1))
    cc = (cp.arange(slm_w, dtype=cp.float32) - (slm_w - 1) * 0.5).reshape((1, -1))
    r2 = rr * rr + cc * cc
    amp = cp.exp(-r2 / (w * w)).astype(cp.float32, copy=False)
    amp_l2 = cp.sqrt(cp.sum(amp * amp))
    if float(amp_l2) == 0.0:
        raise ValueError("Gaussian amplitude L2 norm is zero; check parameters")
    amp = amp / amp_l2

    _gaussian_amp_l2_cache[key] = amp
    return amp
