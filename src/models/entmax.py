import torch


def _entmax15_threshold_and_support(
    values: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    sorted_values, _ = torch.sort(values, dim=dim, descending=True)
    count = values.shape[dim]
    rho_shape = [1] * values.ndim
    rho_shape[dim] = count
    rho = torch.arange(
        1,
        count + 1,
        dtype=values.dtype,
        device=values.device,
    ).view(rho_shape)
    mean = sorted_values.cumsum(dim) / rho
    mean_square = sorted_values.square().cumsum(dim) / rho
    variance_sum = rho * (mean_square - mean.square())
    delta = ((1.0 - variance_sum) / rho).clamp_min(0.0)
    thresholds = mean - torch.sqrt(delta)
    support_size = (
        thresholds <= sorted_values
    ).sum(dim=dim, keepdim=True)
    return thresholds.gather(dim, support_size - 1)


class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: torch.Tensor, dim: int) -> torch.Tensor:
        normalized = values - values.amax(dim=dim, keepdim=True)
        normalized = normalized / 2.0
        threshold = _entmax15_threshold_and_support(
            normalized,
            dim,
        )
        probability = (normalized - threshold).clamp_min(0.0).square()
        ctx.dim = int(dim)
        ctx.save_for_backward(probability)
        return probability

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (probability,) = ctx.saved_tensors
        generalized_derivative = torch.sqrt(probability)
        projected = gradient * generalized_derivative
        normalizer = generalized_derivative.sum(
            dim=ctx.dim,
            keepdim=True,
        ).clamp_min(1e-12)
        correction = projected.sum(
            dim=ctx.dim,
            keepdim=True,
        ) / normalizer
        return (
            projected - correction * generalized_derivative,
            None,
        )


def entmax15(values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _Entmax15.apply(values, int(dim))


class _EntmaxBisect(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        alpha: float,
        dim: int,
        iterations: int,
    ) -> torch.Tensor:
        alpha = float(alpha)
        dim = int(dim)
        power = 1.0 / (alpha - 1.0)
        scaled = (alpha - 1.0) * values
        maximum = scaled.amax(dim=dim, keepdim=True)
        lower = maximum - 1.0
        upper = maximum
        for _ in range(int(iterations)):
            threshold = 0.5 * (lower + upper)
            probability = (
                scaled - threshold
            ).clamp_min(0.0).pow(power)
            mass = probability.sum(dim=dim, keepdim=True)
            lower = torch.where(mass > 1.0, threshold, lower)
            upper = torch.where(mass > 1.0, upper, threshold)
        threshold = 0.5 * (lower + upper)
        probability = (
            scaled - threshold
        ).clamp_min(0.0).pow(power)
        probability = probability / probability.sum(
            dim=dim,
            keepdim=True,
        ).clamp_min(1e-12)
        ctx.alpha = alpha
        ctx.dim = dim
        ctx.save_for_backward(probability)
        return probability

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (probability,) = ctx.saved_tensors
        if abs(ctx.alpha - 2.0) <= 1e-8:
            generalized_derivative = (
                probability > 0.0
            ).to(probability.dtype)
        else:
            generalized_derivative = probability.pow(
                2.0 - ctx.alpha
            )
        projected = gradient * generalized_derivative
        normalizer = generalized_derivative.sum(
            dim=ctx.dim,
            keepdim=True,
        ).clamp_min(1e-12)
        correction = projected.sum(
            dim=ctx.dim,
            keepdim=True,
        ) / normalizer
        return (
            projected - correction * generalized_derivative,
            None,
            None,
            None,
        )


def entmax(
    values: torch.Tensor,
    alpha: float = 1.5,
    dim: int = -1,
    iterations: int = 50,
) -> torch.Tensor:
    alpha = float(alpha)
    if abs(alpha - 1.0) <= 1e-8:
        return torch.softmax(values, dim=dim)
    if abs(alpha - 1.5) <= 1e-8:
        return entmax15(values, dim=dim)
    return _EntmaxBisect.apply(
        values,
        alpha,
        int(dim),
        int(iterations),
    )
