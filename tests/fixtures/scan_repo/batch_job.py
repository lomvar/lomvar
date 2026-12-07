# ruff: noqa
import anthropic
import openai


def submit(requests):
    c = anthropic.Anthropic()
    return c.messages.batches.create(requests=requests)  # MARK:batch_anth


def submit_oai(file_id):
    o = openai.OpenAI()
    return o.batches.create(  # MARK:batch_oai
        input_file_id=file_id, endpoint="/v1/chat/completions", completion_window="24h"
    )
