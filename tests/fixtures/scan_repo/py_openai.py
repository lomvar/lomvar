# ruff: noqa
from openai import OpenAI

client = OpenAI()


def chat(text):
    return client.chat.completions.create(  # MARK:oai_chat
        model="test-oai",
        messages=[{"role": "user", "content": text}],
    )


def chat_bounded(text):
    return client.chat.completions.create(  # MARK:oai_chat_bounded
        model="gpt-5-mini",
        messages=[{"role": "user", "content": text}],
        max_completion_tokens=200,
    )


def responses_call(text):
    return client.responses.create(  # MARK:oai_resp
        model="test-oai", input=text
    )


def poll(queue):
    while queue:
        item = queue.pop()
        client.responses.create(  # MARK:oai_resp_loop
            model="test-oai", input=item, max_output_tokens=50
        )


def with_kwargs(**kw):
    return client.chat.completions.create(model="test-oai", messages=[], **kw)  # MARK:oai_spread
