# ruff: noqa
import litellm

MODEL_NAME = "test-medium"


def one(text):
    return litellm.completion(model="test-oai", messages=[])  # MARK:lit_one


async def many(items):
    for it in items:
        await litellm.acompletion(model=MODEL_NAME, messages=[], max_tokens=64)  # MARK:lit_loop
