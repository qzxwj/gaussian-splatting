"""Iteration-exact schedule for Representative--Residual compression training."""


def validate_rr_schedule(args):
    densify_until = int(args.densify_until_iter)
    qat_from = int(args.rr_qat_from_iter)
    rate_from = int(args.rr_rate_from_iter)
    iterations = int(args.iterations)
    warmup = int(args.rr_rate_warmup)

    if not densify_until < qat_from <= rate_from <= iterations:
        raise ValueError(
            "RR schedule must satisfy densify_until_iter < rr_qat_from_iter "
            "<= rr_rate_from_iter <= iterations"
        )
    if warmup < 0:
        raise ValueError("--rr_rate_warmup must be non-negative")
    if warmup and rate_from + warmup - 1 > iterations:
        raise ValueError("RR rate warmup must finish by --iterations")
    qat_warmup = int(getattr(args, "rr_qat_warmup", 0))
    if qat_warmup < 0:
        raise ValueError("--rr_qat_warmup must be non-negative")
    if qat_warmup and qat_from + qat_warmup - 1 > rate_from:
        raise ValueError("RR QAT warmup must finish by --rr_rate_from_iter")
    mask_from = int(getattr(args, "rr_mask_from_iter", rate_from))
    if not rate_from <= mask_from <= iterations:
        raise ValueError(
            "RR schedule must satisfy rr_rate_from_iter "
            "<= rr_mask_from_iter <= iterations"
        )


def rr_training_stage(iteration, args):
    """Return the compression lifecycle stage for one completed iteration."""
    iteration = int(iteration)
    if iteration < int(args.densify_until_iter):
        return "structure"
    if iteration == int(args.densify_until_iter):
        return "structure_finalize"
    if iteration < int(args.rr_qat_from_iter):
        return "full_precision"
    qat_warmup = int(getattr(args, "rr_qat_warmup", 0))
    if qat_warmup and iteration <= int(args.rr_qat_from_iter) + qat_warmup - 1:
        return "qat_warmup"
    if getattr(args, "rr_codec", None) == "rrgs3":
        if iteration < int(args.rr_rate_from_iter):
            return "qat"
        if iteration < int(getattr(args, "rr_mask_from_iter", args.rr_rate_from_iter)):
            return "ecvq_rate"
        if iteration < int(args.rr_entropy_assignment_from_iter):
            return "ecvq_mask"
        return "ecvq_entropy_constrained"
    if iteration < int(args.rr_rate_from_iter):
        return "qat"
    warmup = int(args.rr_rate_warmup)
    if warmup and iteration <= int(args.rr_rate_from_iter) + warmup - 1:
        return "rate_warmup"
    return "rate_full"


def rr_rate_weight(iteration, args):
    """Rate multiplier with zero at activation and an inclusive linear ramp."""
    iteration = int(iteration)
    rate_from = int(args.rr_rate_from_iter)
    target = (
        float(getattr(args, "rr_v3_rate_weight", 1.0))
        if getattr(args, "rr_codec", None) == "rrgs3"
        else float(args.rr_lambda_rate)
    )
    if iteration < rate_from:
        return 0.0
    warmup = int(args.rr_rate_warmup)
    if warmup <= 1:
        return target
    progress = min(1.0, float(iteration - rate_from) / float(warmup - 1))
    return target * progress


def rr_qat_strength(iteration, args):
    """Blend from the full-precision model to the hard QAT proxy."""
    iteration = int(iteration)
    qat_from = int(args.rr_qat_from_iter)
    if iteration < qat_from:
        return 0.0
    warmup = int(getattr(args, "rr_qat_warmup", 0))
    if warmup <= 1:
        return 1.0
    return min(1.0, float(iteration - qat_from) / float(warmup - 1))
