export function create(x: number) {
  return x + 1;
}

for (let i = 0; i < 3; i++) {
  create(i);
}

const messages = { create };
messages.create(1);
