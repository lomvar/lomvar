# ruff: noqa
from google import genai
import google.generativeai as legacy

client = genai.Client()


def new_sdk(text):
    return client.models.generate_content(  # MARK:gem_new
        model="gemini-2.5-flash", contents=text
    )


def old_sdk(text):
    m = legacy.GenerativeModel("gemini-2.5-pro")
    return m.generate_content(text)  # MARK:gem_old
