// Thin client for the FastAPI sidecar. Every POST carries the client header the server requires.
const HEADERS = { "Content-Type": "application/json", "X-Budget-Agent": "1" };

async function errorText(res) {
  try {
    const data = await res.json();
    const detail = data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => d.msg).join(", ");
  } catch {
    /* not JSON */
  }
  return `שגיאת שרת (${res.status})`;
}

export async function getInfo() {
  const res = await fetch("/api/info");
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export async function post(path, body = {}) {
  const res = await fetch(path, { method: "POST", headers: HEADERS, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

// POST and read the NDJSON event stream line by line.
export async function stream(path, body, onEvent) {
  const res = await fetch(path, { method: "POST", headers: HEADERS, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(await errorText(res));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, index).trim();
      buffer = buffer.slice(index + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer));
}

export function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(new Error("לא הצלחתי לקרוא את הקובץ"));
    reader.readAsDataURL(file);
  });
}
