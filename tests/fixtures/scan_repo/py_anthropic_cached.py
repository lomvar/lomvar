# ruff: noqa
import anthropic

client = anthropic.Anthropic()


def ask(question):
    return client.messages.create(  # MARK:cached
        model="claude-opus-5-5",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "ZEBRA-SENTINEL-CACHED long stable instructions",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": question}],
    )
