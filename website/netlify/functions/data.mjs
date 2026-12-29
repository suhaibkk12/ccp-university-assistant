import { extractText, getDocumentProxy } from "unpdf";
import { answerWaiting, fail, hash, indexChunks, readAll, sameSite, split, store, userOf } from "../../lib/core.mjs";

// Documents, tasks and automatic answers of one person.
const MAX_FILE = 4 * 1024 * 1024, MAX_TEXT = 150000, MAX_DOCS = 10;

async function upload(req, user, context) {
  const name = (new URL(req.url).searchParams.get("name") || "").replace(/[^\p{L}\p{M}\p{N} ._()-]/gu, "_").slice(-100);
  if (!/\.(pdf|txt|md)$/i.test(name)) return fail(415, "file_type");
  if (Number(req.headers.get("content-length")) > MAX_FILE) return fail(413, "file_size");
  const data = new Uint8Array(await req.arrayBuffer());
  if (data.length > MAX_FILE) return fail(413, "file_size");
  const id = hash(name).slice(0, 24), docs = await readAll(`docs/${user}/`);
  if (docs.length >= MAX_DOCS && !docs.some((d) => d.id === id)) return fail(409, "file_limit");
  let text;
  try { text = /\.pdf$/i.test(name) ? (await extractText(await getDocumentProxy(data), { mergePages: true })).text : new TextDecoder().decode(data); }
  catch { return fail(422, "file_read"); }
  if (text.length > MAX_TEXT) return fail(413, "file_long");
  const parts = split(text);
  if (!parts.length) return fail(422, "file_empty");
  const chunks = await indexChunks(name.replace(/\.\w+$/, ""), parts);
  await store().setJSON(`docs/${user}/${id}`, { name, chunks, time: Date.now() });
  context.waitUntil(answerWaiting(user).catch((e) => console.error("Automation failed:", e.message)));
  return Response.json({ name });
}

export default async (req, context) => {
  if (!sameSite(req)) return fail(403, "forbidden");
  const user = userOf(req), url = new URL(req.url), kind = { documents: "docs", tasks: "tasks", updates: "updates" }[url.pathname.split("/").pop()];
  if (!user || !kind) return fail(400, "bad_request");
  try {
    if (req.method === "POST") return kind === "docs" ? await upload(req, user, context) : fail(405, "bad_request");
    if (req.method === "DELETE") {
      const id = url.searchParams.get("id") || "";
      if (!/^[a-f0-9-]{8,40}$/.test(id)) return fail(400, "bad_request");
      await store().delete(`${kind}/${user}/${id}`);
      return Response.json({ ok: true });
    }
    const rows = await readAll(`${kind}/${user}/`);
    return Response.json(rows.map(({ chunks, time, ...r }) => r), { headers: { "cache-control": "no-store" } });
  } catch (error) {
    console.error("Data error:", error.status, error.message);
    return fail(error.status === 429 ? 429 : 502, error.status === 429 ? "busy" : "ai_error");
  }
};

export const config = { path: ["/api/documents", "/api/tasks", "/api/updates"], method: ["GET", "POST", "DELETE"],
  rateLimit: { windowLimit: 60, windowSize: 60, aggregateBy: ["ip", "domain"] } };
