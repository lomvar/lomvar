import OpenAI from "openai";

const openai = new OpenAI();

export async function summarizeAction(text: string) {
  "use server";
  const r = await openai.chat.completions.create({ // MARK:tsx_oai
    model: "test-oai",
    max_tokens: 100,
    messages: [{ role: "user", content: text }],
  });
  return r;
}
