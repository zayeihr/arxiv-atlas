from opentelemetry import trace


def get_current_span_details():
    """Helper to extract hex Trace/Span IDs for debugging."""
    span = trace.get_current_span()
    ctx = span.get_span_context()

    # Convert Integers to Hex strings
    trace_id_hex = format(ctx.trace_id, "032x")
    span_id_hex = format(ctx.span_id, "016x")

    return {
        "trace_id": trace_id_hex,
        "span_id": span_id_hex,
        "is_recording": span.is_recording(),
        "is_valid": ctx.is_valid,
    }
