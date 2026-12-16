import os

import pytest

from npgraph import config
from npgraph.llm_client import GroqClient


@pytest.mark.live
def test_groq_returns_text():
    config.load_env()
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY is not set")
    client = GroqClient(config.CACHE_DIR, config.DAILY_REQUEST_BUDGET)
    out = client.chat(config.AUX_MODEL, [{"role": "user", "content": "Reply with the word OK."}],
                      temperature=0, max_tokens=100, reasoning_effort="low")
    assert out["content"].strip()
