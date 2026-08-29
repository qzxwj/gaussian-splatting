"""Iteration-exact schedule for end-to-end compression training."""


def validate_compression_schedule(args):
    densify_until = int(args.densify_until_iter)
    qat_from = int(args.compression_qat_from_iter)
    rate_from = int(args.compression_rate_from_iter)
    iterations = int(args.iterations)
    warmup = int(args.compression_rate_warmup)

    if not densify_until < qat_from <= rate_from <= iterations:
        raise ValueError(
            "compression schedule must satisfy densify_until_iter < compression_qat_from_iter "
            "<= compression_rate_from_iter <= iterations"
        )
    if warmup < 0:
        raise ValueError("--compression_rate_warmup must be non-negative")
    if warmup and rate_from + warmup - 1 > iterations:
        raise ValueError("compression rate warmup must finish by --iterations")
    qat_warmup = int(getattr(args, "compression_qat_warmup", 0))
    if qat_warmup < 0:
        raise ValueError("--compression_qat_warmup must be non-negative")
    if qat_warmup and qat_from + qat_warmup - 1 > rate_from:
        raise ValueError("compression QAT warmup must finish by --compression_rate_from_iter")


def compression_training_stage(iteration, args):
    """Return the compression lifecycle stage for one completed iteration."""
    iteration = int(iteration)
    if iteration < int(args.densify_until_iter):
        return "structure"
    if iteration == int(args.densify_until_iter):
        return "structure_finalize"
    if iteration < int(args.compression_qat_from_iter):
        return "full_precision"
    qat_warmup = int(getattr(args, "compression_qat_warmup", 0))
    if qat_warmup and iteration <= int(args.compression_qat_from_iter) + qat_warmup - 1:
        return "qat_warmup"
    if iteration < int(args.compression_rate_from_iter):
        return "qat"
    warmup = int(args.compression_rate_warmup)
    if warmup and iteration <= int(args.compression_rate_from_iter) + warmup - 1:
        return "rate_warmup"
    return "rate_full"


def compression_rate_weight(iteration, args):
    """Rate multiplier with zero at activation and an inclusive linear ramp."""
    iteration = int(iteration)
    rate_from = int(args.compression_rate_from_iter)
    target = float(args.compression_lambda_rate)
    if iteration < rate_from:
        return 0.0
    warmup = int(args.compression_rate_warmup)
    if warmup <= 1:
        return target
    progress = min(1.0, float(iteration - rate_from) / float(warmup - 1))
    return target * progress


def compression_qat_strength(iteration, args):
    """Blend from the full-precision model to the hard QAT proxy."""
    iteration = int(iteration)
    qat_from = int(args.compression_qat_from_iter)
    if iteration < qat_from:
        return 0.0
    warmup = int(getattr(args, "compression_qat_warmup", 0))
    if warmup <= 1:
        return 1.0
    return min(1.0, float(iteration - qat_from) / float(warmup - 1))
