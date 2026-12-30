"""Temperature-dependent lateral copper links for adaptive thermal solves."""
import numpy as np
import scipy.sparse as sp

from physics_nonlinear import copper_k_at_temp
from .interfaces import (add_contact_conductance, add_corner_conductance, apply_cut_rays,
                         apply_exact_width, cut_rays)


class CopperLaw:
    """Return changes from the immutable board, keeping nominal via wells and barrels."""

    def __init__(self, net, cfg, *, scale_raster=False):
        self.net = net
        board, mesh = net.problem.board, net.mesh
        self.params = (float(cfg.get('kRef', 398.)), float(cfg.get('aK', -.13)),
                       float(cfg.get('tRef', 25.)))
        level = int(cfg.get('level', 1))
        self.local = level == 2
        self.area_weights = mesh.area / mesh.area.sum()
        self.thickness = np.asarray(board.copper_thickness)
        self.resin = board.layer_laminate()[0]
        cached_rays = getattr(net.links, 'cut_rays_cache', None)
        self.rays = cached_rays if cached_rays is not None else (
            tuple(cut_rays(net.problem, mesh)) if mesh.cut_copper else ())
        self.exact_width = getattr(net.links, 'exact_width_faces', None) or ()
        self.contacts = getattr(net.links, 'raster_contacts', ())
        self.corners = getattr(net.links, 'gray_corners', ())
        self.raster_k0 = self._raster_k0() if scale_raster and level == 1 else None

    def _raster_k0(self):
        """Only full raster layers have a separate parallel copper path on every face."""
        net = self.net
        mesh = net.mesh
        topology = getattr(mesh, 'raster_topology', None)
        layers = list(range(len(self.thickness)))
        faces = len(mesh.faces)
        channel = getattr(net.links, 'foil_copper', None)
        nominal = net.problem.board.materials.k_copper
        if (topology is None or not faces or self.rays or mesh.cut_copper
                or not np.isfinite(nominal) or nominal <= 0.
                or channel is None or channel.shape != net.links.foil.shape
                or sorted(topology.source_layers) != layers
                or sorted(entry[0] for entry in self.exact_width) != layers):
            return None
        # A face count alone does not exclude duplicate IDs or a missing face.
        # Check once at setup. Retain no extra matrix or face arrays.
        try:
            for entry in self.exact_width:
                ids = entry[1]
                if ids.shape != (faces,):
                    return None
                for i in range(0, faces, 65536):
                    end = min(i + 65536, faces)
                    if not np.array_equal(ids[i:end], np.arange(i, end)):
                        return None
        except MemoryError:
            return None
        return float(nominal)

    def raster_delta(self, rise):
        """Layer-average copper increments and total conductance at hanging faces."""
        net = self.net
        links = net.links
        layers = len(self.thickness)
        temp = np.asarray(rise).reshape(-1)[:net.board_size].reshape(net.mesh.copper.shape)
        # At one k per layer, di/k + dj/k = (di+dj)/k. Only the copper
        # channel scales linearly. Series contacts are updated separately.
        # The immutable reference uses the board material, not cfg.kRef.
        k = copper_k_at_temp(net.ambient + (temp @ self.area_weights)[:, None], *self.params)
        delta = links.foil_copper[:layers] * ((k - self.raster_k0) / self.raster_k0)
        add_contact_conductance(delta, self.contacts, self.thickness, self.resin, k, self.raster_k0)
        add_corner_conductance(delta, self.corners, self.thickness, self.resin, k, self.raster_k0)
        h = net.hanging
        hanging = links.foil[:, h] + links.substrate[:, h]
        hanging[:layers] += delta[:, h]
        return delta, hanging

    def foil_conductance(self, rise, *, subset=None, direct=None):
        """Evaluate the foil links, optionally on a cut with compact leaf and face IDs."""
        net = self.net
        mesh = net.mesh if subset is None else subset
        tables = self if subset is None else subset
        temp = np.asarray(rise).reshape(-1)[:net.board_size].reshape(net.mesh.copper.shape)
        if not self.local:
            temp = (temp @ self.area_weights)[:, None]
        elif subset is not None:
            temp = temp[:, subset.leaves]
        copper = np.broadcast_to(copper_k_at_temp(net.ambient + temp, *self.params),
                                 mesh.copper.shape)
        k = np.where(mesh.copper, copper, self.resin[:, None])
        i, j, axis = mesh.faces.T
        half = mesh.pitch[axis] / 2
        width = mesh.pitch[1-axis] * mesh.size[j]
        foil = self.thickness[:, None] * width / (
            half*mesh.size[i]/k[:, i] + half*mesh.size[j]/k[:, j])
        if direct is not None:
            direct[:] = np.where(mesh.copper[:, i] & mesh.copper[:, j], foil, 0.)
        apply_cut_rays(mesh, tables.rays, foil, self.thickness, self.resin, copper, direct)
        apply_exact_width(mesh, tables.exact_width, foil, direct, self.thickness, self.resin, copper)
        add_contact_conductance(foil, tables.contacts, self.thickness, self.resin, copper)
        add_corner_conductance(foil, tables.corners, self.thickness, self.resin, copper)
        if mesh.face_aperture is not None:
            foil = foil * mesh.face_aperture[None, :]
            if direct is not None:
                direct *= mesh.face_aperture[None, :]
        return foil

    def update(self, rise):
        """Return a symmetric signed Laplacian and full hanging-face conductances."""
        if self.raster_k0 is not None:
            delta, hanging = self.raster_delta(rise)
            return self._laplacian(delta), hanging
        net = self.net
        links = net.links
        layers = len(self.thickness)
        foil = self.foil_conductance(rise)
        h = net.hanging
        hanging = links.foil[:, h] + links.substrate[:, h]
        hanging[:layers] = foil[:, h] + links.substrate[:layers, h]
        foil -= links.foil[:layers]
        return self._laplacian(foil), hanging

    def _laplacian(self, delta):
        # Only changed horizontal links contribute. Their signed increments
        # can be negative even though the resulting conductances stay positive.
        net = self.net
        ids = np.flatnonzero(delta)
        adj = sp.csr_matrix((delta.ravel()[ids], (net.start[ids], net.end[ids])),
                            shape=net.K.shape)
        adj = adj + adj.T
        return sp.diags(np.asarray(adj.sum(axis=1)).ravel(), format='csr') - adj
