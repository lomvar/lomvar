import Anthropic from "@anthropic-ai/sdk";

const MODEL = "test-medium";
const client = new Anthropic();
const SYSTEM = "ZEBRA-SENTINEL-TS you are a helpful assistant";

export async function one(text: string) {
  return client.messages.create({ // MARK:ts_anth_one
    model: "test-large",
    max_tokens: 512,
    system: SYSTEM,
    messages: [{ role: "user", content: text }],
  });
}

export async function many(items: string[]) {
  for (const item of items) {
    await client.messages.create({ // MARK:ts_anth_loop
      model: MODEL,
      max_tokens: 64,
      messages: [{ role: "user", content: item }],
    });
  }
}

const note = "client.messages.create({ model: 'test-large' })";
// client.messages.create({ model: "test-large" })
