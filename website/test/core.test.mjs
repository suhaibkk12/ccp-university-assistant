import test from "node:test";
import assert from "node:assert/strict";
import { calculate, split, userOf } from "../lib/core.mjs";

test("the calculator follows operator order", () => {
  assert.equal(calculate("(2400 * 15 / 100) + 350"), 710);
  assert.equal(calculate("2 ** 10"), 1024);
  assert.equal(calculate("-3 + 1,200"), 1197);
});
test("the calculator rejects code and impossible sums", () => {
  for (const bad of ["process.exit()", "1/0", "2+", "(1", ""]) assert.throws(() => calculate(bad));
});
test("documents are split by heading and size", () => {
  const parts = split("# One\nfirst\n# Two\n" + "word ".repeat(1000));
  assert.equal(parts[0].heading, "One");
  assert.ok(parts.length > 4 && parts.every((p) => p.text.length <= 1000));
});
test("only valid browser ids are accepted", () => {
  const req = (id) => new Request("https://x.test", { headers: { "x-user": id } });
  assert.equal(userOf(req("short")), null);
  assert.match(userOf(req("a".repeat(32))), /^[a-f0-9]{40}$/);
});
