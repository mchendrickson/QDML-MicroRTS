def is_ray_memory_error(error, ray):
    """Return whether a Ray error reports node or worker memory exhaustion."""
    if isinstance(error, ray.exceptions.OutOfMemoryError):
        return True

    message = str(error).lower()
    return any(
        marker in message
        for marker in ("out of memory", "oom kill", "low on memory", "memory pressure")
    )
