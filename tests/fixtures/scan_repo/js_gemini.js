import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({});

export async function g(text) {
  return ai.models.generateContent({ // MARK:js_gem
    model: "gemini-2.5-flash",
    contents: text,
  });
}

let i = 0;
while (i < 3) {
  await ai.models.generateContent({ model: "gemini-2.5-flash", contents: "x" }); // MARK:js_gem_loop
  i++;
}
