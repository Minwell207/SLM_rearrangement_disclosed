from numpy import (
    arange,
    array,
    asarray,
    mean,
    ndarray,
)


def square(Nx: int, Ny: int, ax: float, ay: float) -> ndarray:
    """Create a square Nx x Ny lattice with constants ax and ay."""
    ax *= 1e-6  # m
    ay *= 1e-6  # m

    atom_list = []
    u = [0, ay]
    v = [ax, 0]
    for i in range(Ny):
        for j in range(Nx):
            x = i * u[0] + j * v[0]
            y = i * u[1] + j * v[1]
            atom_list.append([0, x, y, 0])

    if len(atom_list) == 0:
        return array([[]])

    return centering(atom_list)


def centering(atom_list: list[list[float]]) -> ndarray:
    """Return a centered array whose center of mass is at 0."""
    atom_array = asarray(atom_list)
    center_mass = mean(atom_array[:, 1:], axis=0)
    atom_array[:, 1:] -= center_mass

    return atom_array


def globalshift(
    atom_list: list[list[float]],
    shiftx: float,  # um
    shifty: float,  # um
    shiftz: float,  # um
) -> ndarray:
    """Shift all atoms globally by (shiftx, shifty, shiftz) in micrometers."""
    shiftx *= 1e-6  # m
    shifty *= 1e-6  # m
    shiftz *= 1e-6  # m

    atom_array = asarray(atom_list)
    atom_array[:, 1] += shiftx
    atom_array[:, 2] += shifty
    atom_array[:, 3] += shiftz

    return atom_array


def add_index(
    atom_list: list[list[float]],
) -> ndarray:
    """Add index to atom list."""
    atom_array = asarray(atom_list)
    N = atom_array.shape[0]
    idx = arange(N).reshape((N, 1))
    atom_array[:, 0] = idx[:, 0]
    return atom_array
