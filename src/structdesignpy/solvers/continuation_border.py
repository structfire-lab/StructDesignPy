"""Sparse equilibrium/control border, extracted from the existing continuation core."""


def bordered_tangent(tangent, p, row):
    from scipy.sparse import bmat, csc_matrix

    return bmat(
        [
            [tangent, csc_matrix(-p[:, None])],
            [csc_matrix(row[:-1][None, :]), csc_matrix([[row[-1]]])],
        ],
        format='csc',
    )
