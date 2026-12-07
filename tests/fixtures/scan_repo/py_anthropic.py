# ruff: noqa
"""Fixture: Anthropic call-sites. ZEBRA-SENTINEL-DOCSTRING"""
import anthropic

MODEL_BIG = "test-large"
client = anthropic.Anthropic()

SYSTEM = "ZEBRA-SENTINEL-SYSTEM you are a helpful assistant"


def summarize(text):
    return client.messages.create(  # MARK:anth_const
        model=MODEL_BIG,
        max_tokens=512,
        system=SYSTEM,
        messages=[{"role": "user", "content": text}],
    )


def classify_all(tickets):
    out = []
    for t in tickets:
        r = client.messages.create(  # MARK:anth_loop
            model="test-medium",
            max_tokens=16,
            messages=[{"role": "user", "content": t}],
        )
        out.append(r)
    return out


def stream_reply(text):
    with client.messages.stream(  # MARK:anth_stream
        model="test-medium",
        max_tokens=256,
        messages=[{"role": "user", "content": text}],
    ) as s:
        return s.get_final_message()


def dynamic(model_name, text):
    return client.messages.create(  # MARK:anth_dynamic
        model=model_name, max_tokens=8, messages=[]
    )
