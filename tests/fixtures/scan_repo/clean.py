# ruff: noqa
"""Clean file: nothing here should trigger. client.messages.create( appears only in text."""
import json


def completion(x):
    return x + 1


total = 0
for i in range(3):
    total += completion(i)

NOTE = "later call client.chat.completions.create(model='x')"  # client.messages.create(


class Registry:
    def create(self):
        return json.dumps({})


registry = Registry()
registry.create()


class Slack:
    class messages:
        @staticmethod
        def create(text):
            return text


Slack.messages.create(text="hi")
