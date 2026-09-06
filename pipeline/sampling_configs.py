# Sampling profiles used by the EGSciQA-PT generation pipeline.

# Thinking mode for evidence-grounded answer generation and retrieval.
THINKING_ON = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
}

# Non-thinking mode for document cards, claim/question generation, and
# groundability annotation.
THINKING_OFF_GENERAL = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
}

# Deterministic selection for universal self-consistency.
USC_SELECTION = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
}
