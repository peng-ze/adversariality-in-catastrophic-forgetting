import numpy as np



def cdf_generate(
                    eigenvalues,
                    weights,
                    num_bins=10000,
                    overhead=0.01,
                    weighted_by_self=False,
                    interpolated=True,
                    rank_only=False
):

    eigenvalues = np.array(eigenvalues)
    weights = np.array(weights)

    if interpolated:
        if rank_only:
            raise NotImplemented()
        lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + overhead
        lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - overhead

        grids = np.linspace(lambda_min, lambda_max, num=num_bins)

        num_runs = eigenvalues.shape[0]
        cdf_output = np.zeros((num_runs, num_bins))

        for i in range(num_runs):
            for j in range(num_bins):
                x = grids[j]
                if weighted_by_self:
                    cdf_output[i, j] = (weights[i, :] * eigenvalues[i, :] * (eigenvalues[i, :] >= x)).sum()
                else:
                    cdf_output[i, j] = (weights[i, :] * (eigenvalues[i, :] >= x)).sum()
        cdf = np.mean(cdf_output, axis=0)
        normalization = cdf[0]
    else:
        raise NotImplemented()
        sorted_indices = np.argsort(eigenvalues, axis=1)
        eigenvalues = np.take_along_axis(eigenvalues, sorted_indices, axis=1)
        weights = np.take_along_axis(weights, sorted_indices, axis=1)

        x = np.arange(len(eigenvalues)) if rank_only else eigenvalues
        density = weights * eigenvalues if weighted_by_self else weights

        x = np.stack([x, x], axis=1).flatten()
        density = np.stack([density, np.zeros_like(density)], axis=1).flatten()





        normalization = cdf[-1]

    cdf = cdf / normalization
    return cdf, grids