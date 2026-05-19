"""Note:
Bit arrays are represented as the following rule:
E E L
E E L
L E L
=> bitstring = 101001001,
where L represents loaded sites (1) and E represents empty sites (0).
In this code, the bitstring is stored as an integer.
"""

import copy
from collections import deque
from collections.abc import Iterator
from typing import Literal

import numpy as np
import scipy
from numpy.typing import NDArray


class PrepareBlockDecomposition:
    """Class for preparing block decomposition for path-matching algorithm."""

    def __init__(
        self,
        initial_arr_pos: NDArray,
        initial_arr_shape: tuple[int, int],
        initial_arr_spacing: tuple[float, float],
        final_arr_pos: NDArray,
        final_arr_shape: tuple[int, int],
        final_arr_spacing: tuple[float, float],
        block_shape: tuple[int, int],
    ):
        """Initialize PrepareBlockDecomposition class.

        Args:
            initial_arr_pos: NDArray, shape (N_init, 4),
                initial array positions [[0, x0, y0, z0], [1, x1, y1, z1], ...]
            initial_arr_shape: Tuple[int, int],
                shape of the initial array (Nx, Ny)
            initial_arr_spacing: Tuple[float, float],
                spacing of the initial array (ax, ay) in m

            final_arr_pos: NDArray, shape (N_fin, 4),
                final array positions [[0, x0, y0, z0], [1, x1, y1, z1], ...]
            final_arr_shape: Tuple[int, int],
                shape of the final array (Nx, Ny)
            final_arr_spacing: Tuple[float, float],
                spacing of the final array (ax, ay) in m

            block_shape: Tuple[int, int],
                Number of blocks in each dimension (NBx, NBy)
        """
        self.initial_arr_pos = initial_arr_pos  # units in m
        self.initial_arr_shape = initial_arr_shape
        self.initial_arr_ax = initial_arr_spacing[0]  # units in m
        self.initial_arr_ay = initial_arr_spacing[1]  # units in m

        self.final_arr_pos = final_arr_pos  # units in m
        self.final_arr_shape = final_arr_shape
        self.final_arr_ax = final_arr_spacing[0]  # units in m
        self.final_arr_ay = final_arr_spacing[1]  # units in m

        self.block_shape = block_shape

        # Determine block edges
        self.x_edges_init, self.y_edges_init = self.assign_blocks(
            self.initial_arr_pos, self.initial_arr_ax, self.initial_arr_ay
        )  # units in m
        self.x_edges_fin, self.y_edges_fin = self.assign_blocks(
            self.final_arr_pos, self.final_arr_ax, self.final_arr_ay
        )  # units in m

        # Precompute data for initial array
        self.bitarr_init_block = self.get_bitarr_inblock()
        self.ub_id_x_init, self.ub_id_y_init = self.get_upperbound_site_id()

        # Precompute data for final array
        self.final_arr_pos_inblock = self.get_final_arr_pos_inblock()
        self.final_NumOfSites_inblock = self.get_final_NumOfSites_inblock(
            self.final_arr_pos_inblock
        )

    def assign_blocks(
        self, atom_arr_pos: NDArray, ax: float, ay: float, buffer_scale: float = 0.1
    ) -> tuple[list[float], list[float]]:
        """Determine block edges for dividing atom list into blocks.

        Args:
        atom_arr_pos: NDArray, shape (N_site, 4),
            Array positions [[0, x0, y0, z0], [1, x1, y1, z1], ...]
        ax (float):
            Lattice constant in x direction (m).
        ay (float):
            Lattice constant in y direction (m).
        buffer_scale (float, optional):
            Scale factor for buffer zone around edges. Defaults to 0.1.
            buffer is shifted outward by ax*buffer_scale or ay*buffer_scale.

        Returns:
            tuple[list[float], list[float]]:
                Two lists containing the x and y edges of the blocks. units in m.
                for example, given x positions of initial array are [0,1,2,3,4,5]
                and block boundaries are represented as 0,1|2,3|4,5,
                then x_edges = [-ax*buffer_scale, 1.5, 3.5, 5+ax*buffer_scale]

        Note:
            It is worth to determine block edges so that each block contains approximately equal number of sites
            for initial and final arrays respectively, which gets the matching algorithm faster.
        """
        Nxblock, Nyblock = self.block_shape

        # divide initial array into equal parts
        x_edges = (
            [np.min(atom_arr_pos[:, 1]) - ax * buffer_scale]
            + [
                (np.max(atom_arr_pos[:, 1]) - np.min(atom_arr_pos[:, 1])) / Nxblock * i
                + np.min(atom_arr_pos[:, 1])
                for i in range(1, Nxblock)
            ]
            + [np.max(atom_arr_pos[:, 1]) + ax * buffer_scale]
        )
        y_edges = (
            [np.min(atom_arr_pos[:, 2]) - ay * buffer_scale]
            + [
                (np.max(atom_arr_pos[:, 2]) - np.min(atom_arr_pos[:, 2])) / Nyblock * i
                + np.min(atom_arr_pos[:, 2])
                for i in range(1, Nyblock)
            ]
            + [np.max(atom_arr_pos[:, 2]) + ay * buffer_scale]
        )

        return x_edges, y_edges

    def get_bitarr_inblock(
        self,
    ) -> list[list[int]]:
        """Get site-id in binary-integer representation of sites within each block for initial array.

        Returns:
            list[list[int]]: shape=(Nyblock, Nxblock)
                2D list of site IDs in binary-integer representation for each block in initial array.
                bitarr_init_block[i][j]: bitarray for block (i,j).
                To see the actual bits, use format(bitarr_init_block[i][j], 'b').
        """
        Nxblock, Nyblock = self.block_shape

        bitarr_init_block = [[int(0)] * Nxblock for _ in range(Nyblock)]
        for i in range(Nyblock):
            # determine block edges in y direction
            y_edge_low, y_edge_high = self.y_edges_init[i], self.y_edges_init[i + 1]
            for j in range(Nxblock):
                # determine block edges in x direction
                x_edge_low, x_edge_high = self.x_edges_init[j], self.x_edges_init[j + 1]

                # find sites within the block
                site_id_in_block = np.where(
                    (self.initial_arr_pos[:, 1] > x_edge_low)
                    & (self.initial_arr_pos[:, 1] <= x_edge_high)
                    & (self.initial_arr_pos[:, 2] > y_edge_low)
                    & (self.initial_arr_pos[:, 2] <= y_edge_high)
                )[0].tolist()

                for ind in site_id_in_block:
                    bitarr_init_block[i][j] |= 1 << int(ind)

        return bitarr_init_block

    def get_upperbound_site_id(
        self,
    ) -> tuple[list[int], list[int]]:
        """Get upper bound site IDs for each block in initial array.

        Returns:
            tuple[list[int], list[int]]:
                Two lists containing the upper bound site IDs for each block in x and y directions.
                ub_id_x[j]: upper bound site ID for block in x direction. shape=(Nxblock,)
                ub_id_y[i]: upper bound site ID for block in y direction. shape=(Nyblock,)
        """
        Nxblock, Nyblock = self.block_shape

        ub_id_x = [int(0)] * Nxblock
        ub_id_y = [int(0)] * Nyblock
        for i in range(Nyblock):
            # determine block edges in y direction
            y_edge_low, y_edge_high = self.y_edges_init[i], self.y_edges_init[i + 1]
            for j in range(Nxblock):
                # determine block edges in x direction
                x_edge_low, x_edge_high = self.x_edges_init[j], self.x_edges_init[j + 1]

                site_id_in_block = np.where(
                    (self.initial_arr_pos[:, 1] > x_edge_low)
                    & (self.initial_arr_pos[:, 1] <= x_edge_high)
                    & (self.initial_arr_pos[:, 2] > y_edge_low)
                    & (self.initial_arr_pos[:, 2] <= y_edge_high)
                )[0].tolist()

                ub_id_x[j] = int(site_id_in_block[-1]) % int(self.initial_arr_shape[0])
                ub_id_y[i] = int(site_id_in_block[-1]) // int(self.initial_arr_shape[0])

        return ub_id_x, ub_id_y

    def get_final_arr_pos_inblock(
        self,
    ) -> NDArray:
        """Get final array positions within each block.

        Returns:
            NDArray: shape=(Nyblock, Nxblock, NumOfSites_in_block, 4)
                2D list of final array positions within each block.
                final_arr_pos_inblock[i][j]:
                    list of final array positions within block (i,j).
                    the list contains arrays of shape (4,) representing [id, x, y, z].
        """
        Nxblock, Nyblock = self.block_shape

        final_arr_pos_inblock = np.empty((Nyblock, Nxblock), dtype=object)
        for i in range(Nyblock):
            # determine block edges in y direction
            y_edge_low, y_edge_high = self.y_edges_fin[i], self.y_edges_fin[i + 1]
            for j in range(Nxblock):
                # determine block edges in x direction
                x_edge_low, x_edge_high = self.x_edges_fin[j], self.x_edges_fin[j + 1]

                site_id_in_block = np.where(
                    (self.final_arr_pos[:, 1] > x_edge_low)
                    & (self.final_arr_pos[:, 1] <= x_edge_high)
                    & (self.final_arr_pos[:, 2] > y_edge_low)
                    & (self.final_arr_pos[:, 2] <= y_edge_high)
                )[0]

                final_arr_pos_inblock[i, j] = self.final_arr_pos[site_id_in_block]

        return final_arr_pos_inblock

    def get_final_NumOfSites_inblock(self, final_arr_pos_inblock: NDArray) -> NDArray:
        """Get number of final array sites within each block.

        Args:
            final_arr_pos_inblock: NDArray, shape=(Nyblock, Nxblock, NumOfSites_in_block, 4)
                2D list of final array positions within each block.

        Returns:
            NDArray[int]: shape=(Nyblock, Nxblock)
                2D list of number of final array sites within each block.
                final_NumOfSites_inblock[i][j]:
                    number of final array sites within block (i,j).
        """
        Nxblock, Nyblock = self.block_shape

        final_NumOfSites_inblock = np.empty((Nyblock, Nxblock), dtype=int)
        for i in range(Nyblock):
            for j in range(Nxblock):
                final_NumOfSites_inblock[i, j] = len(final_arr_pos_inblock[i, j])

        return final_NumOfSites_inblock


class PathMatching:
    """Class for performing path-matching algorithm."""

    def __init__(
        self,
        block_decomp: PrepareBlockDecomposition,
    ) -> None:
        """Initialize PathMatching class.

        Args:
            block_decomp: PrepareBlockDecomposition,
                Precomputed block decomposition data.
        """
        self.initial_arr_pos = (
            block_decomp.initial_arr_pos
        )  # units in m [[id, x, y, z], ...]
        self.initial_arr_shape = block_decomp.initial_arr_shape  # (Nx, Ny)

        self.initial_site_id_inblock = (
            block_decomp.bitarr_init_block
        )  # shape=(Nyblock, Nxblock)
        self.ubx = block_decomp.ub_id_x_init  # size=Nxblock
        self.uby = block_decomp.ub_id_y_init  # size=Nyblock

        self.final_arr_pos_inblock = (
            block_decomp.final_arr_pos_inblock
        )  # shape=(Nyblock, Nxblock, 4) [[id, x, y, z], ...]
        self.final_arr_pos = (
            block_decomp.final_arr_pos
        )  # units in m [[id, x, y, z], ...]
        self.final_nsites_inblock = (
            block_decomp.final_NumOfSites_inblock
        )  # shape=(Nyblock, Nxblock)

        self.final_natom = len(
            block_decomp.final_arr_pos
        )  # total number of atoms in final array

    def prepare_BlockDecomposition(
        self,
        loaded_site_bitstring: int,
    ) -> tuple[list[list[int]], NDArray[np.int_]]:
        """Calculate loaded site IDs in each block and delta for path-matching.

        Args:
            loaded_site_bitstring: int
                Bitstring representing (interger form) loaded sites in the initial array.
                To see the actual bits, use format(loaded_site_bitstring, 'b').

        Returns:
            tuple[list[list[int]], NDArray[np.int_]]:
                loaded_site_id_inblock: list[list[int]], shape=(Nyblock, Nxblock)
                    2D list of loaded site IDs within each block.
                    loaded_site_id_inblock[i][j]: int,
                        bitarray for loaded site IDs within block (i,j).
                        To see the actual bits, use format(loaded_site_id_inblock[i][j], 'b').

                delta: NDArray[np.int_], shape=(Nyblock, Nxblock)
                    2D list of differences between number of loaded initial sites and final sites within each block
                    delta[i][j]:
                        difference for block (i,j).
                        delta[i][j] = (number of loaded initial sites in block (i,j)) - (number of final sites in block (i,j))
        """
        Nyblock, Nxblock = self.final_nsites_inblock.shape

        loaded_site_id_inblock = [[int(0)] * Nxblock for _ in range(Nyblock)]
        delta = np.zeros((Nyblock, Nxblock), dtype=int)
        # get loaded site IDs in each block, and delta
        for i in range(Nyblock):
            for j in range(Nxblock):
                loaded_site_id_inblock[i][j] = (
                    loaded_site_bitstring & self.initial_site_id_inblock[i][j]
                )

                nsite_loaded_inblock = loaded_site_id_inblock[i][j].bit_count()
                delta[i][j] = nsite_loaded_inblock - self.final_nsites_inblock[i][j]

        return loaded_site_id_inblock, delta

    def greedy_nearest_assignment(
        self,
        delta: NDArray[np.int_],
    ) -> tuple[list[list[int]], list[list[int]], bool]:
        """Perform greedy nearest assignment to compute transfer matrices.

        The function computes transfer matrices tx and ty that
        consist of the number of atoms to move between neighboring blocks.
        Greedy nearest algorithm (fast BFS version):
            1. Find the block with the largest demand (most negative delta).
            2. Perform BFS (Breadth-First Search) to find the nearest supply block (positive delta).
            3. Assign atoms along the path from supply to demand block.
            4. Update supply and demand, repeat until all demand is satisfied or no supply left.

        Args:
            delta: NDArray[np.int_]
                2D list of differences between number of loaded initial sites and final sites within each block.
                delta[i][j]:
                    difference for block (i,j).
                    delta[i][j] = (number of loaded initial sites in block (i,j)) - (number of final sites in block (i,j))

        Returns:
            tuple[list[list[int]], list[list[int]], bool]:
                tx: list[list[int]], shape=(Nyblock, Nxblock-1)
                    Transfer matrix that consists of the number of atoms to move in x direction.
                ty: list[list[int]], shape=(Nyblock-1, Nxblock)
                    Transfer matrix that consists of the number of atoms to move in y direction.
                success: bool
                    True if all demand is satisfied, False if atom shortage occurs.
        """
        Nyblock = int(delta.shape[0])
        Nxblock = int(delta.shape[1])

        # categorize blocks into supply (delta > 0) and demand (delta < 0)
        supply: dict[tuple[int, int], int] = {
            (r, c): int(delta[r, c])
            for r in range(Nyblock)
            for c in range(Nxblock)
            if delta[r, c] > 0
        }
        demand: dict[tuple[int, int], int] = {
            (r, c): -int(delta[r, c])
            for r in range(Nyblock)
            for c in range(Nxblock)
            if delta[r, c] < 0
        }

        def __neighbors(r: int, c: int) -> Iterator[tuple[int, int]]:
            # yield neighboring block coordinates
            if r > 0:
                yield (r - 1, c)
            if r < Nyblock - 1:
                yield (r + 1, c)
            if c > 0:
                yield (r, c - 1)
            if c < Nxblock - 1:
                yield (r, c + 1)

        # initialize transfer matrices
        tx = [[int(0)] * (Nxblock - 1) for _ in range(Nyblock)]
        ty = [[int(0)] * Nxblock for _ in range(Nyblock - 1)]

        # perform greedy nearest assignment
        while demand:
            # find the demand cell with the largest demand
            dcell = max(demand, key=lambda k: demand[k])
            dr, dc = dcell

            # BFS to find the nearest supply cell
            visited = np.full((Nyblock, Nxblock), False)
            parent = {}  # to reconstruct path
            q = deque([dcell])  # queue for BFS
            visited[dr, dc] = True  # mark demand cell as visited
            found = None  # to store found supply cell

            # BFS loop
            while q and found is None:
                r, c = q.popleft()
                for nr, nc in __neighbors(r, c):
                    # skip if already visited
                    if visited[nr, nc]:
                        continue

                    # mark as visited and set parent
                    visited[nr, nc] = True
                    parent[(nr, nc)] = (r, c)
                    # check if it's a supply cell
                    if (nr, nc) in supply:
                        found = (nr, nc)
                        break
                    q.append((nr, nc))

            # if no supply cell found, return failure
            if found is None:
                # print(
                #     "Atom shortage: not enough supply to meet demand. Try increasing the initial loading fraction or adjusting block size."
                # )
                return tx, ty, False

            # reconstruct path and assign atoms
            # determine amount to transfer
            amt = min(demand[dcell], supply[found])

            # trace back the path from supply to demand
            cur = found
            # assign amt along the path
            while cur != dcell:
                nxt = parent[cur]
                r1, c1 = cur
                r2, c2 = nxt

                if r1 == r2:
                    # horizontal
                    if c1 > c2:
                        tx[r1][c2] += amt
                    else:
                        tx[r1][c1] -= amt
                else:
                    # vertical
                    if r1 > r2:
                        ty[r2][c1] += amt
                    else:
                        ty[r1][c1] -= amt

                cur = nxt

            supply[found] -= amt
            demand[dcell] -= amt
            if supply[found] == 0:
                del supply[found]
            if demand[dcell] == 0:
                del demand[dcell]

        return tx, ty, True

    def assign_atoms_interblock(
        self,
        loaded_site_id_inblock: list[list[int]],
        tx: list[list[int]],
        ty: list[list[int]],
    ) -> tuple[list[list[int]], bool]:
        """Assign atoms to move between adjacent blocks based on transfer matrices.
        assignment is done by bitwise operations on the loaded site IDs within each block.

        Args:
            loaded_site_id_inblock: list[list[int]], shape=(Nyblock, Nxblock)
                2D list of loaded site IDs within each block.
                loaded_site_id_inblock[i][j]: int,
                    bitarray for loaded site IDs within block (i,j).
                    To see the actual bits, use format(loaded_site_id_inblock[i][j], 'b').
            tx: list[list[int]], shape=(Nyblock, Nxblock-1)
                Transfer matrix that consists of the number of atoms to move in x direction.
            ty: list[list[int]], shape=(Nyblock-1, Nxblock)
                Transfer matrix that consists of the number of atoms to move in y direction.

        Returns:
            tuple[list[list[int]], bool]:
                transfer_site_id: list[list[int]], shape=(Nyblock, Nxblock)
                    2D list of site IDs to be transferred between blocks, where the site IDs are categorized by each block.
                    transfer_site_id[i][j]: int,
                        bitarray for site IDs to be transferred into block (i,j).
                        To see the actual bits, use format(transfer_site_id[i][j], 'b').
                success: bool
                    True if assignment is successful, False if atom shortage occurs.
        """
        # make a copy to avoid modifying the original
        transfer_site_id = copy.deepcopy(loaded_site_id_inblock)

        # precompute bitmasks for extracting rows and columns
        xones = int(2 ** self.initial_arr_shape[0] - 1)
        yones = int(
            (2 ** (self.initial_arr_shape[0] * self.initial_arr_shape[1]) - 1)
            // (2 ** self.initial_arr_shape[0] - 1)
        )

        Nyblock, Nxblock = int(self.final_nsites_inblock.shape[0]), int(
            self.final_nsites_inblock.shape[1]
        )

        # assign atoms that are moved from a supply block closest to a demand block in x direction
        for i in range(Nxblock - 1):
            for j in range(Nyblock):
                # skip if no atoms to move
                if tx[j][i] == 0:
                    continue

                direction = int(tx[j][i] < 0)  # 0 for right, 1 for left
                supply, demand = (j, i + 1 - direction), (
                    j,
                    i + direction,
                )  # block coordinates
                sign = 1 - 2 * direction  # +1 for right, -1 for left

                diff = 0
                natom_inter = 0
                x_inter = int(
                    self.ubx[i] + 1 - direction
                )  # starting x position in supply block
                tx_abs = abs(tx[j][i])

                # loop to find atoms to move
                while True:
                    # extract line of atoms at x_inter
                    diff_line = transfer_site_id[supply[0]][supply[1]] & (
                        yones << x_inter
                    )
                    natom_line = diff_line.bit_count()  # number of atoms in the line

                    # if enough atoms in the line, take them all
                    if natom_inter + natom_line < tx_abs:
                        diff |= diff_line
                        x_inter += sign
                        natom_inter += natom_line

                        # return in the case of atom shortage in supply block
                        if x_inter < 0 or x_inter >= self.initial_arr_shape[0]:
                            # print(
                            #     "Atom shortage in supply block during inter-block assignment. Try increasing the initial loading fraction or adjusting block size."
                            # )
                            return transfer_site_id, False
                    else:  # take only the required number of atoms
                        # select the remaining atoms needed
                        for _ in range(tx_abs - natom_inter):
                            diff |= diff_line & -diff_line
                            diff_line &= diff_line - 1
                        break
                transfer_site_id[supply[0]][supply[1]] ^= diff
                transfer_site_id[demand[0]][demand[1]] |= diff

        # assign atoms that are moved from a supply block closest to a demand block in y direction
        for i in range(Nyblock - 1):
            for j in range(Nxblock):
                # skip if no atoms to move
                if ty[i][j] == 0:
                    continue

                direction = int(ty[i][j] < 0)  # 0 for down, 1 for up
                supply, demand = (i + 1 - direction, j), (
                    i + direction,
                    j,
                )  # block coordinates
                sign = 1 - 2 * direction  # +1 for down, -1 for up

                diff = 0
                natom_inter = 0
                y_inter = (
                    self.uby[i] + 1 - direction
                )  # starting y position in supply block
                ty_abs = abs(ty[i][j])

                # loop to find atoms to move
                while True:
                    # extract line of atoms at y_inter
                    diff_line = transfer_site_id[supply[0]][supply[1]] & (
                        xones << int(y_inter * self.initial_arr_shape[0])
                    )
                    natom_line = diff_line.bit_count()  # number of atoms in the line

                    # if enough atoms in the line, take them all
                    if natom_inter + natom_line < ty_abs:
                        diff |= diff_line
                        y_inter += sign
                        natom_inter += natom_line
                        # return in the case of atom shortage in supply block
                        if y_inter < 0 or y_inter >= self.initial_arr_shape[1]:
                            # print(
                            #     "Atom shortage in supply block during inter-block assignment. Try increasing the initial loading fraction or adjusting block size."
                            # )
                            return transfer_site_id, False
                    else:  # take only the required number of atoms
                        # select the remaining atoms needed
                        for _ in range(ty_abs - natom_inter):
                            diff |= diff_line & -diff_line
                            diff_line &= diff_line - 1
                        break
                transfer_site_id[supply[0]][supply[1]] ^= diff
                transfer_site_id[demand[0]][demand[1]] |= diff

        return transfer_site_id, True

    def get_bit_positions_fast(
        self,
        bitarray: int,
    ) -> list[int]:
        """Get locations of 1 in the bitstring.

        ex. bitarray = 100110 (binary) -> positions = [1, 2, 5]

        Args:
            bitarray: int
                Bitarray in integer representation.
                To see the actual bits, use format(bitarray, 'b').

        Returns:
            list[int]:
                Array of site indices where bits are 1.
        """
        # Elements coming from NumPy arrays can be numpy.int64, which doesn't
        # implement Python-int methods like .bit_length().
        bitarray = int(bitarray)
        positions = []
        while bitarray:
            lsb = bitarray & -bitarray
            positions.append(lsb.bit_length() - 1)
            bitarray &= bitarray - 1
        return positions

    def matching_algo(
        self,
        pos_init: NDArray,
        pos_fin: NDArray,
    ) -> tuple[NDArray, NDArray]:
        """Determine moving paths for loaded atoms to final configuration.

        Args:
            pos_init: NDArray, shape (N_init, 3)
                initial positions of loaded atoms [[id, x, y], ...]
            pos_fin: NDArray, shape (N_fin, 3)
                final desired positions of atoms [[id, x, y], ...]

        Returns:
            tuple[NDArray, NDArray]:
                pairs of indices representing the assignment from initial to final positions.
                pos_init_idx: NDArray, shape=(N_fin,)
                    List of loaded atoms' indices in the initial positions.
                    The atom at pos_init[pos_init_idx[i]] is moved to pos_fin[pos_fin_idx[i]].
                pos_fin_idx: NDArray, shape=(N_fin,)
                    List of desired final positions' indices.
                    pos_fin[pos_fin_idx[i]] is the target position for the atom at pos_init[pos_init_idx[i]].

        Note:
            cdist and linear_sum_assignment get faster after they are called once due to internal optimizations.
        """
        # compute cost matrix based on Euclidean distance
        cost = scipy.spatial.distance.cdist(pos_init, pos_fin, metric="sqeuclidean")
        # solve assignment problem using Hungarian algorithm
        pos_init_idx, pos_fin_idx = scipy.optimize.linear_sum_assignment(cost)

        return pos_init_idx, pos_fin_idx

    def path_matching(
        self,
        loaded_site_bitstring: int,
    ) -> tuple[NDArray[np.uint32], bool]:
        """Perform path-matching algorithm to determine moving paths for loaded atoms to final configuration.

        Args:
            loaded_site_bitstring: int
                Bitstring representing (interger form) loaded sites in the initial array.
                To see the actual bits, use format(loaded_site_bitstring, 'b').

        Returns:
            tuple[NDArray[np.uint32], bool]:
                pairs_idx: NDArray[np.uint32], shape=(N_final, 2)
                    Array of pairs of indices representing the assignment from initial to final positions.
                    pairs_idx[i, 0]: index of loaded atom in initial positions.
                    pairs_idx[i, 1]: index of desired final position.
                success: bool
                    True if path-matching is successful, False if atom shortage occurs.
        """
        pairs_idx = np.empty((self.final_natom, 2), dtype=np.uint32)
        Nyblock, Nxblock = int(self.final_nsites_inblock.shape[0]), int(
            self.final_nsites_inblock.shape[1]
        )

        # Step 1: Get loaded site IDs within each block
        # and the difference number of atoms (delta) between loaded and final within each block
        loaded_site_id_inblock, delta = self.prepare_BlockDecomposition(
            loaded_site_bitstring
        )

        # Step 2: Compute transfer matrices using greedy nearest assignment
        tx, ty, success = self.greedy_nearest_assignment(delta)
        if not success:
            # atom shortage occurred. return failure
            # Try increasing the initial loading fraction
            # or adjusting block size.
            return pairs_idx, False

        # Step 3: Assign atoms to move between adjacent blocks
        transfer_site_id, success = self.assign_atoms_interblock(
            loaded_site_id_inblock, tx, ty
        )
        if not success:
            # atom shortage occurred. return failure
            # Try increasing the initial loading fraction
            # or adjusting block size.
            return pairs_idx, False

        # Step 4: Within each block, perform matching algorithm
        # and record the pairs of indices
        nfilled = 0
        for block_y in range(Nyblock):
            for block_x in range(Nxblock):
                # devide loaded initial site positions within the block
                initial_site_pos_inblock = np.take(
                    self.initial_arr_pos,
                    self.get_bit_positions_fast(transfer_site_id[block_y][block_x]),
                    axis=0,
                )
                # determine pairs using matching algorithm
                init_idx, fin_idx = self.matching_algo(
                    initial_site_pos_inblock[:, [1, 2]],
                    self.final_arr_pos_inblock[block_y, block_x][:, [1, 2]],
                )

                # record pairs of indices
                nfilled_new = nfilled + len(init_idx)
                pairs_idx[nfilled:nfilled_new, 0] = initial_site_pos_inblock[
                    init_idx, 0
                ]
                pairs_idx[nfilled:nfilled_new, 1] = self.final_arr_pos_inblock[
                    block_y, block_x
                ][fin_idx, 0]
                nfilled = nfilled_new

        return pairs_idx, True
