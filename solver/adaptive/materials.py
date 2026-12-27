"""Temperature-dependent lateral copper links for adaptive thermal solves."""
import numpy as np
import scipy.sparse as sp

from physics_nonlinear import copper_k_at_temp
from .interfaces import apply_cut_rays, apply_exact_width, cut_rays


class CopperLaw:
    """Return changes from the immutable board, keeping nominal via wells and barrels."""

    def __init__(self, net, cfg):
        self.net = net
        board, mesh = net.problem.board, net.mesh
        self.params = (float(cfg.get('kRef', 398.)), float(cfg.get('aK', -.13)),
                       float(cfg.get('tRef', 25.)))
        self.local = int(cfg.get('level', 1)) == 2
        self.area_weights = mesh.area / mesh.area.sum()
        self.thickness = np.asarray(board.copper_thickness)
        self.resin = board.layer_laminate()[0]
        cached_rays = getattr(net.links, 'cut_rays_cache', None)
        self.rays = cached_rays if cached_rays is not None else (
            tuple(cut_rays(net.problem, mesh)) if mesh.cut_copper else ())
        self.exact_width = getattr(net.links, 'exact_width_faces', None) or ()

    def update(self, rise):
        """Return a symmetric signed Laplacian and full hanging-face conductances."""
        net = self.net
        mesh, links = net.mesh, net.links
        layers = len(self.thickness)
        temp = np.asarray(rise).reshape(-1)[:net.board_size].reshape(mesh.copper.shape)
        if not self.local:
            temp = (temp @ self.area_weights)[:, None]
        copper = np.broadcast_to(copper_k_at_temp(net.ambient + temp, *self.params),
                                 mesh.copper.shape)
        k = np.where(mesh.copper, copper, self.resin[:, None])
        i, j, axis = mesh.faces.T
        half = mesh.pitch[axis] / 2
        width = mesh.pitch[1-axis] * mesh.size[j]
        foil = self.thickness[:, None] * width / (
            half*mesh.size[i]/k[:, i] + half*mesh.size[j]/k[:, j])
        apply_cut_rays(mesh, self.rays, foil, self.thickness, self.resin, copper)
        apply_exact_width(mesh, self.exact_width, foil, None, self.thickness, self.resin, copper)
        if mesh.face_aperture is not None:
            foil = foil * mesh.face_aperture[None, :]
        h = net.hanging
        hanging = links.foil[:, h] + links.substrate[:, h]
        hanging[:layers] = foil[:, h] + links.substrate[:layers, h]

        # Only changed horizontal links contribute. Their signed increments
        # can be negative even though the resulting conductances stay positive.
        foil -= links.foil[:layers]
        ids = np.flatnonzero(foil)
        adj = sp.csr_matrix((foil.ravel()[ids], (net.start[ids], net.end[ids])),
                            shape=net.K.shape)
        adj = adj + adj.T
        return sp.diags(np.asarray(adj.sum(axis=1)).ravel(), format='csr') - adj, hanging
