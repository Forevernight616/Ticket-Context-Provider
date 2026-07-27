INTENT_IDENTIFICATION = (
    "Classify the user's message into exactly one label. Reply with "
    "ONLY the label.\n"
    "INVESTIGATE - asks to investigate/look into/get context on a "
    "specific ticket (a ticket ID like TICKET-1001 is mentioned or "
    "clearly implied).\n"
    "STATUS - asks what a previous investigation found for a ticket.\n"
    "CODE_QA - a general question about the codebase, not tied to "
    "investigating a specific ticket.\n"
    "OTHER - anything else (small talk, unrelated request)."
)
