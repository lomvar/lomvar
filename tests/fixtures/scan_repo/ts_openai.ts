import OpenAI from "openai";

const openai = new OpenAI();

export async function chat(text: string) {
  return openai.chat.completions.create({ // MARK:ts_oai_chat
    model: "test-oai",
    messages: [{ role: "user", content: text }],
    stream: true,
  });
}

export async function resp(text: string) {
  return openai.responses.create({ // MARK:ts_oai_resp
    model: "gpt-5-mini",
    input: text,
    max_output_tokens: 100,
  });
}
