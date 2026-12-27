"""V10 controlled comparisons. The matched sheet law is diagnostic only."""
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np

from adaptive import assembly, coupled
from adaptive.recovery import resample
from electrical.dc import Circuit
from verify_adaptive import coupled_payload, report, solve


def compare():
    shape = (40, 80)
    ref, field, regular, _ = solve(coupled_payload(False)[0], shape)
    original_net = coupled.CoupledNetwork
    interfaces = assembly.interfaces
    map_to_heat = Circuit.map_to_heat

    def fine_mesh(problem, mesh, iterative, display):
        return original_net(problem, coupled.build(problem, .25, 0, max_extra_level=0), iterative, display)

    def matched_sheet(problem, mesh, metal_area):
        links = interfaces(problem, mesh, metal_area)
        i, j, axis = mesh.faces.T
        width = mesh.pitch[1-axis]*mesh.size[j]
        resistance = .5*mesh.pitch[axis]*(mesh.size[i]/links.sheet[:, i] +
                                          mesh.size[j]/links.sheet[:, j])
        links.substrate = width/resistance-links.foil
        return links

    def matched_map(circuit, net):
        map_to_heat(circuit, regular)
        x, y = net.mesh.origin.T
        ids = y*shape[1]+x
        assert np.all(net.mesh.size == 1)
        rows = np.arange(net.nl)[:, None]*len(ids)+ids
        circuit.mapping = circuit.mapping[rows.ravel()]

    def average_only(net, state):
        layers = net.problem.board.layers
        return resample(net.mesh, state.T, shape=shape).reshape(-1, layers, *shape).astype(np.float32)

    for name, fine, sheet, mapping in [('original', False, False, False),
                                        ('reconstructed', False, False, False),
                                        ('same_contact', False, True, False),
                                        ('fine', True, False, False),
                                        ('fine_contact', True, True, False),
                                        ('fine_contact_map', True, True, True)]:
        with ExitStack() as stack:
            if name == 'original':
                stack.enter_context(patch('adaptive.recovery.display_field', average_only))
            if fine:
                stack.enter_context(patch.object(coupled, 'CoupledNetwork', fine_mesh))
            if sheet:
                stack.enter_context(patch.object(assembly, 'interfaces', matched_sheet))
            if mapping:
                stack.enter_context(patch.object(Circuit, 'map_to_heat', matched_map))
            result, reconstructed, net, _ = solve(coupled_payload(True)[0], shape)
        assert result['electrical']['thermal_mesh'] == 'quadtree'
        error = reconstructed-field
        maximum = float(np.max(abs(error)))
        peak = result['electrical']['peak_C']-ref['electrical']['peak_C']
        report(name, max_K=maximum, signed_peak_K=peak)
        if name == 'original':
            layer, row, col = np.unravel_index(abs(error[0, 0]).argmax(), field.shape[2:])
            mesh = net.mesh
            ids = resample(mesh, np.arange(len(mesh.size)), shape=shape)[0]
            point = field[0, 0, layer, row, col]
            mean = field[0, 0, layer][ids == ids[row, col]].mean()
            report('worst_pixel', layer=int(layer)+1, x_mm=float((col+.5)*.25),
                   y_mm=float((row+.5)*.25), averaging_K=float(mean-point),
                   discrete_K=float(reconstructed[0, 0, layer, row, col]-mean))
        if name == 'reconstructed':
            assert maximum < .55
        if mapping:
            assert maximum < .02


if __name__ == '__main__':
    compare()
