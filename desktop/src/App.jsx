import { useCallback, useEffect, useRef, useState } from "react";
import { fileToBase64, getInfo, post, stream } from "./api.js";
import { renderMarkdown } from "./markdown.js";

const NODE_LABELS = {
  guardrail: "בדיקת תחום (Guardrail)",
  refuse: "סירוב מנומס",
  load_transactions: "קריאת הקובץ",
  categorize: "סיווג הוצאות",
  compute_summary: "חישוב סיכומים",
  draft_report: "ניסוח הדוח",
  evaluate_report: "בדיקת איכות (Evaluator)",
  approve_save: "ממתין לאישור שלך",
  save_report: "שמירת הדוח",
  chat: "ניסוח תשובה",
  tools: "הפעלת כלים",
};

const TOOL_LABELS = {
  search_budget_tips: "חיפוש במאגר המדריכים (RAG)",
  get_category_total: "סכום לפי קטגוריה",
  list_transactions: "רשימת תנועות",
  get_monthly_overview: "סיכום חודשי",
  get_recurring_and_anomalies: "תשלומים חוזרים וחריגות",
};

const SUGGESTIONS = [
  "איך בונים תקציב חודשי למשפחה?",
  "איך לחסוך בחשבון החשמל?",
  "כמה כדאי לשים בקרן חירום?",
];

const newId = () => (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
const usd = (n) => `$${(n || 0).toFixed(5)}`;
const num = (n) => (n || 0).toLocaleString("en-US");

function Icon({ name }) {
  const paths = {
    help: "M12 18h.01M9.1 9a3 3 0 1 1 4.2 2.7c-.8.4-1.3 1.1-1.3 2V14",
    plus: "M12 5v14M5 12h14",
    download: "M12 4v11m0 0-4-4m4 4 4-4M5 20h14",
    send: "M5 12h14M13 6l6 6-6 6",
    file: "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5",
    tool: "M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z",
    check: "M5 13l4 4L19 7",
    x: "M6 6l12 12M18 6 6 18",
    alert: "M12 9v4m0 4h.01M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
    key: "M15 7a4 4 0 1 1-3.9 5H8v3H5v-3H3V9h8.1A4 4 0 0 1 15 7z",
  };
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  );
}

function Markdown({ text }) {
  return <div className="md" dangerouslySetInnerHTML={{ __html: renderMarkdown(text) }} />;
}

function Approval({ item, onDecide }) {
  const [name, setName] = useState("");
  const [renaming, setRenaming] = useState(false);
  const details = item.details || {};
  const decided = item.status !== "pending";
  return (
    <div className={`card approval ${decided ? "decided" : ""}`}>
      <div className="approval-head">
        <span className="badge amber">HITL</span>
        <strong>{details.title || "אישור פעולה"}</strong>
      </div>
      <p className="muted">
        הדוח יישמר בקובץ: <code dir="ltr">{details.path}</code>
      </p>
      {decided ? (
        <p className={`decision ${item.status}`}>
          {item.status === "approved" ? "אישרת את השמירה" : "בחרת לא לשמור"}
        </p>
      ) : (
        <>
          {renaming && (
            <input
              className="input"
              placeholder="שם קובץ חדש, למשל: דוח נובמבר"
              value={name}
              onChange={(e) => setName(e.target.value)}
              autoFocus
            />
          )}
          <div className="row">
            <button className="btn primary" onClick={() => onDecide(item, true, renaming ? name : "")}>
              <Icon name="check" /> אישור ושמירה
            </button>
            {!renaming && (
              <button className="btn" onClick={() => setRenaming(true)}>
                שינוי שם הקובץ
              </button>
            )}
            <button className="btn ghost" onClick={() => onDecide(item, false)}>
              <Icon name="x" /> ביטול
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function Item({ item, onDecide }) {
  switch (item.kind) {
    case "user":
      return (
        <div className="msg user">
          {item.file ? (
            <span className="file-chip">
              <Icon name="file" /> {item.file}
            </span>
          ) : (
            item.text
          )}
        </div>
      );
    case "assistant":
      return (
        <div className={`msg assistant ${item.streaming ? "streaming" : ""}`}>
          <Markdown text={item.text} />
        </div>
      );
    case "tool":
      return (
        <div className="tool-chip">
          <Icon name="tool" /> מפעיל כלי: {TOOL_LABELS[item.name] || item.name}
          {item.args && Object.keys(item.args).length > 0 && (
            <span className="args" dir="ltr">
              {Object.entries(item.args)
                .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
                .join(", ")}
            </span>
          )}
        </div>
      );
    case "approval":
      return <Approval item={item} onDecide={onDecide} />;
    case "error":
      return (
        <div className="card error">
          <Icon name="alert" /> <span>{item.text}</span>
        </div>
      );
    case "usage":
      return (
        <div className="usage-line">
          {item.calls} קריאות למודל · {num(item.input)} / {num(item.output)} טוקנים · {usd(item.cost)}
          {item.theoretical > item.cost && <> (תאורטי {usd(item.theoretical)})</>}
        </div>
      );
    case "notice":
      return <div className="notice">{item.text}</div>;
    default:
      return null;
  }
}

function Modal({ title, onClose, children }) {
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={title}>
        <div className="modal-head">
          <h2>{title}</h2>
          {onClose && (
            <button className="icon-btn" onClick={onClose} aria-label="סגירה">
              <Icon name="x" />
            </button>
          )}
        </div>
        {children}
      </div>
    </div>
  );
}

function Help({ onClose }) {
  return (
    <Modal title="מדריך שימוש קצר" onClose={onClose}>
      <ol className="guide">
        <li>
          <strong>ניתוח קובץ:</strong> גררו לחלון קובץ CSV או PDF של תנועות בנק או אשראי (מכל בנק –
          העמודות מזוהות אוטומטית), או לחצו על אזור הגרירה. אפשר גם "קובץ לדוגמה".
        </li>
        <li>
          <strong>תהליך:</strong> הקובץ נקרא, ההוצאות מסווגות, הסיכומים מחושבים בקוד, והמודל מנסח
          תמונת מצב והמלצות. בדיקת איכות (Evaluator) מוודאת שכל סכום בדוח נלקח מהחישוב.
        </li>
        <li>
          <strong>אישור (HITL):</strong> לפני שמירת הדוח לדיסק תתבקשו לאשר, לבטל או לשנות שם קובץ.
        </li>
        <li>
          <strong>שאלות:</strong> אחרי הניתוח אפשר לשאול "כמה הוצאנו על מזון?". שאלות כלליות על חיסכון
          נענות ממאגר מדריכים (RAG) עם ציון מקור.
        </li>
        <li>
          <strong>תחום:</strong> האייג'נט עונה רק על תקציב משפחתי. ייעוץ השקעות, מס או משפטי – לא.
        </li>
        <li>
          <strong>עלות:</strong> אחרי כל משימה מוצגים הקריאות, הטוקנים והעלות; למעלה – סך השיחה.
        </li>
        <li>
          <strong>תקציר שיחה:</strong> הכפתור למעלה שומר קובץ טקסט בתיקיית reports ומוריד עותק.
        </li>
      </ol>
    </Modal>
  );
}

function KeyDialog({ onSaved }) {
  const [key, setKey] = useState("");
  const [remember, setRemember] = useState(true);
  const [error, setError] = useState("");
  const save = async (e) => {
    e.preventDefault();
    try {
      await post("/api/key", { key, remember });
      onSaved();
    } catch (err) {
      setError(err.message);
    }
  };
  return (
    <Modal title="חיבור ל-OpenRouter">
      <form onSubmit={save} className="stack">
        <p className="muted">
          כדי להתחיל צריך מפתח API של OpenRouter (openrouter.ai ← Keys). המפתח נשמר רק במחשב הזה.
        </p>
        <input
          className="input"
          type="password"
          dir="ltr"
          placeholder="sk-or-v1-..."
          value={key}
          onChange={(e) => setKey(e.target.value)}
          autoFocus
        />
        <label className="check">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          לזכור את המפתח במחשב הזה
        </label>
        {error && <div className="card error">{error}</div>}
        <button className="btn primary" disabled={key.trim().length < 10}>
          <Icon name="key" /> שמירה והתחלה
        </button>
      </form>
    </Modal>
  );
}

export default function App() {
  const [info, setInfo] = useState(null);
  const [bootError, setBootError] = useState("");
  const [threadId, setThreadId] = useState(newId);
  const [model, setModel] = useState("");
  const [items, setItems] = useState([]);
  const [steps, setSteps] = useState([]);
  const [busy, setBusy] = useState(false);
  const [text, setText] = useState("");
  const [session, setSession] = useState(null);
  const [showHelp, setShowHelp] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [toast, setToast] = useState("");
  const listRef = useRef(null);
  const fileRef = useRef(null);
  const streamingId = useRef(null);

  const loadInfo = useCallback(async () => {
    try {
      const data = await getInfo();
      setInfo(data);
      setModel((m) => m || data.default_model);
    } catch {
      setBootError("השרת המקומי לא זמין. נסו להפעיל מחדש את האפליקציה.");
    }
  }, []);

  useEffect(() => {
    loadInfo();
  }, [loadInfo]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [items, steps]);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(""), 4500);
    return () => clearTimeout(timer);
  }, [toast]);

  const add = (item) => setItems((list) => [...list, { id: newId(), ...item }]);

  const onEvent = useCallback((event) => {
    switch (event.type) {
      case "node":
        setSteps((s) => [
          ...s.map((x) => (x.status === "active" ? { ...x, status: "done" } : x)),
          { name: event.name, status: "active" },
        ]);
        break;
      case "token":
        setItems((list) => {
          const id = streamingId.current;
          const current = id && list.find((x) => x.id === id);
          if (current) return list.map((x) => (x.id === id ? { ...x, text: x.text + event.text } : x));
          const fresh = newId();
          streamingId.current = fresh;
          return [...list, { id: fresh, kind: "assistant", text: event.text, streaming: true }];
        });
        break;
      case "tool":
        streamingId.current = null;
        setItems((list) => [
          ...list.filter((x) => !(x.streaming && !x.text.trim())),
          { id: newId(), kind: "tool", name: event.name, args: event.args },
        ]);
        break;
      case "message":
        setItems((list) => {
          const id = streamingId.current;
          streamingId.current = null;
          if (id && list.some((x) => x.id === id)) {
            return list.map((x) => (x.id === id ? { ...x, text: event.content, streaming: false } : x));
          }
          return [...list, { id: newId(), kind: "assistant", text: event.content }];
        });
        break;
      case "approval":
        setItems((list) => [...list, { id: newId(), kind: "approval", status: "pending", ...event }]);
        break;
      case "error":
        setItems((list) => [...list, { id: newId(), kind: "error", text: event.message }]);
        break;
      case "usage":
        setSession(event.session);
        if (event.task.calls) {
          setItems((list) => [
            ...list,
            {
              id: newId(),
              kind: "usage",
              calls: event.task.calls,
              input: event.task.input_tokens,
              output: event.task.output_tokens,
              cost: event.task.cost_usd,
              theoretical: event.task.theoretical_cost_usd,
            },
          ]);
        }
        break;
      default:
        break;
    }
  }, []);

  const run = async (path, body) => {
    setBusy(true);
    streamingId.current = null;
    try {
      await stream(path, body, onEvent);
    } catch (err) {
      add({ kind: "error", text: err.message || "אירעה שגיאה" });
    } finally {
      setItems((list) => list.map((x) => (x.streaming ? { ...x, streaming: false } : x)));
      setSteps((s) => s.map((x) => (x.status === "active" ? { ...x, status: x.name === "approve_save" ? "waiting" : "done" } : x)));
      setBusy(false);
    }
  };

  const send = async (message, display) => {
    const value = (message ?? text).trim();
    if (!value || busy) return;
    setText("");
    setSteps([]);
    add(display || { kind: "user", text: value });
    await run("/api/chat", { thread_id: threadId, text: value, model });
  };

  const decide = async (item, approved, edited = "") => {
    setItems((list) =>
      list.map((x) => (x.id === item.id ? { ...x, status: approved ? "approved" : "rejected" } : x)),
    );
    setSteps((s) => s.map((x) => ({ ...x, status: "done" })));
    await run("/api/resume", { thread_id: threadId, approved, edited: edited || null });
  };

  const analyzeFile = async (file) => {
    if (!file) return;
    if (!/\.(csv|pdf)$/i.test(file.name)) {
      add({ kind: "error", text: "אפשר לנתח קבצי CSV או PDF של תנועות בנק או אשראי." });
      return;
    }
    try {
      const uploaded = await post("/api/upload", { name: file.name, content_b64: await fileToBase64(file) });
      await send(`נתח את הקובץ "${uploaded.path}"`, { kind: "user", file: file.name });
    } catch (err) {
      add({ kind: "error", text: err.message });
    }
  };

  const useSample = async () => {
    try {
      const sample = await post("/api/sample");
      await send(`נתח את הקובץ "${sample.path}"`, { kind: "user", file: sample.name });
    } catch (err) {
      add({ kind: "error", text: err.message });
    }
  };

  const exportSummary = async () => {
    try {
      const data = await post("/api/summary", { thread_id: threadId });
      const url = URL.createObjectURL(new Blob([data.text], { type: "text/plain;charset=utf-8" }));
      const a = Object.assign(document.createElement("a"), { href: url, download: data.filename });
      a.click();
      URL.revokeObjectURL(url);
      setToast(`תקציר השיחה נשמר: ${data.path}`);
    } catch (err) {
      setToast(err.message);
    }
  };

  const newChat = () => {
    setThreadId(newId());
    setItems([]);
    setSteps([]);
    setSession(null);
  };

  useEffect(() => {
    const over = (e) => {
      e.preventDefault();
      setDragging(true);
    };
    const leave = (e) => {
      if (!e.relatedTarget) setDragging(false);
    };
    const drop = (e) => {
      e.preventDefault();
      setDragging(false);
      analyzeFile(e.dataTransfer?.files?.[0]);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  });

  if (bootError) return <div className="boot">{bootError}</div>;
  if (!info) return <div className="boot">טוען…</div>;

  const active = steps.find((s) => s.status === "active");
  const features = info.features || {};

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">₪</span>
          <div>
            <h1>מנהל תקציב משפחתי</h1>
            <span className="sub">Family Budget Manager · v{info.version}</span>
          </div>
        </div>
        <div className="top-actions">
          <select className="select" value={model} onChange={(e) => setModel(e.target.value)} dir="ltr" title="מודל">
            {info.models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <div className="cost-pill" title="עלות ושימוש בשיחה">
            <span>{usd(session?.cost_usd)}</span>
            <small>
              {num((session?.input_tokens || 0) + (session?.output_tokens || 0))} טוקנים · {session?.calls || 0} קריאות
            </small>
          </div>
          <button className="btn" onClick={exportSummary} disabled={!items.length || busy}>
            <Icon name="download" /> תקציר שיחה
          </button>
          <button className="btn" onClick={newChat} disabled={busy}>
            <Icon name="plus" /> שיחה חדשה
          </button>
          <button className="icon-btn round" onClick={() => setShowHelp(true)} aria-label="עזרה" title="עזרה">
            <Icon name="help" />
          </button>
        </div>
      </header>

      <aside className="sidebar">
        <section className="dropzone" onClick={() => fileRef.current?.click()}>
          <Icon name="file" />
          <strong>גררו לכאן קובץ תנועות</strong>
          <span className="muted">CSV או PDF · מכל בנק או חברת אשראי</span>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.pdf"
            hidden
            onChange={(e) => {
              analyzeFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </section>
        <button className="btn wide" onClick={useSample} disabled={busy}>
          נסו עם קובץ לדוגמה
        </button>

        <section className="panel">
          <h3>שלבי הריצה</h3>
          {steps.length === 0 ? (
            <p className="muted small">השלבים יופיעו כאן בזמן אמת.</p>
          ) : (
            <ol className="steps">
              {steps.map((s, i) => (
                <li key={`${s.name}-${i}`} className={s.status}>
                  <span className="dot" />
                  {NODE_LABELS[s.name] || s.name}
                </li>
              ))}
            </ol>
          )}
        </section>

        <section className="panel">
          <h3>הרחבות וכלים</h3>
          <ul className="features">
            <li className={features.rag ? "on" : ""}>RAG – מאגר מדריכי חיסכון</li>
            <li className="on">Guardrail + Evaluator</li>
            <li className="on">HITL – אישור לפני שמירה</li>
            <li className={info.langsmith !== "off" ? "on" : ""}>
              ניטור LangSmith
              <span className="status" dir="ltr">
                {info.langsmith}
              </span>
            </li>
          </ul>
          <details>
            <summary>{info.tools.length} כלים זמינים למודל</summary>
            <ul className="tools">
              {info.tools.map((t) => (
                <li key={t.name} title={t.description}>
                  {TOOL_LABELS[t.name] || t.name}
                </li>
              ))}
            </ul>
          </details>
          <p className="muted small">תיקיית עבודה (דוחות וקבצים):</p>
          <p className="path" dir="ltr">
            {info.workdir}
          </p>
        </section>
      </aside>

      <main className="chat">
        <div className="messages" ref={listRef}>
          {items.length === 0 && (
            <div className="empty">
              <h2>שלום! במה אפשר לעזור בתקציב הבית?</h2>
              <p className="muted">גררו קובץ תנועות לניתוח, או שאלו שאלה:</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} className="chip" onClick={() => send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {items.map((item) => (
            <Item key={item.id} item={item} onDecide={decide} />
          ))}
          {busy && active && (
            <div className="progress">
              <span className="spinner" /> {NODE_LABELS[active.name] || active.name}…
            </div>
          )}
        </div>
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
        >
          <textarea
            rows={1}
            placeholder="כתבו שאלה על תקציב הבית…"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          <button className="btn primary send" disabled={busy || !text.trim()} aria-label="שליחה">
            <Icon name="send" />
          </button>
        </form>
      </main>

      {dragging && (
        <div className="drop-overlay">
          <Icon name="file" />
          שחררו את הקובץ לניתוח
        </div>
      )}
      {toast && <div className="toast">{toast}</div>}
      {showHelp && <Help onClose={() => setShowHelp(false)} />}
      {!info.has_key && <KeyDialog onSaved={loadInfo} />}
    </div>
  );
}
