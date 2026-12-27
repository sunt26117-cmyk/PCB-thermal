"""Repository smoke verification for the ported PCB Thermal Lab 2.9.0 FEM modules."""
import json

from pcbthermal import fem, femcore, femmesh
from pcbthermal.model import Problem


def main():
    problem = Problem.new(
        width_mm=40.0,
        height_mm=30.0,
        layers=4,
        h_top=10.0,
        h_bottom=10.0,
        h_side=None,
    )
    problem.add_full_copper([1, 2, 3, 4])
    problem.add_heater(1, 1.0, rect=(17.0, 12.0, 23.0, 18.0), name='U1')

    unknowns = femmesh.unknowns(problem, 2.0, 6, 2.0)
    n_unknowns = int(unknowns[0]) if isinstance(unknowns, tuple) else int(unknowns)
    result = fem.solve_steady(problem, cell_mm=2.0)

    assert n_unknowns == 12558, f'Expected 12558 unknowns, got {unknowns}'
    assert abs(float(result.t_max) - 79.2844) < 1e-3, result.t_max
    assert abs(float(result.delta_t) - 54.2844) < 1e-3, result.delta_t
    assert abs(float(result.balance_error)) < 1e-9, result.balance_error

    print('FEM_SMOKE', json.dumps(dict(
        femcore_available=bool(femcore.available()),
        unknowns=n_unknowns,
        model=result.model,
        Tmax_C=float(result.t_max),
        delta_T_K=float(result.delta_t),
        balance_error_W=float(result.balance_error),
        shape=list(result.T.shape),
    ), allow_nan=False), flush=True)
    print('FEM_SMOKE_OK', flush=True)


if __name__ == '__main__':
    main()
