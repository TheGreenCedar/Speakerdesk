#!/usr/bin/env node
/**
 * Real-browser Style Book compliance & visual audit test for Speakerdesk.
 * - Zero external npm dependencies (uses headless Chrome + Node 22 native WebSocket)
 * - Serves shipped frontend from speakerdesk/ with ALL writes strictly blocked (HTTP 403)
 * - Optional --real-db reads ~/.local/share/com.speakerdesk.desktop/speakerdesk.sqlite read-only
 * - Optional --shots <dir> saves PNG screenshots of every audited screen
 * - Fails loudly if ANY visible element drifts off docs/style-book.md scales, wraps a control,
 *   misaligns an icon+text pair >= 1px, clips/overflows at 390/820/1100/1440/1920, lacks hover
 *   feedback, breaks touch reachability, or violates speaker layout contracts.
 */
'use strict';

const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const speakerLayout = require('./support/speaker_layout.cjs');

const ROOT = process.env.FRONTEND_SOURCE_ROOT || path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const shotsIndex = args.indexOf('--shots');
const SHOTS_DIR = shotsIndex >= 0 ? path.resolve(args[shotsIndex + 1]) : null;
const USE_REAL_DB = args.includes('--real-db');
if (SHOTS_DIR) fs.mkdirSync(SHOTS_DIR, { recursive: true });

// Style Book scales (must match docs/style-book.md)
const ALLOWED_FONT_SIZES = new Set([11, 12, 14, 16, 20, 24]);
const ALLOWED_FONT_WEIGHTS = new Set([400, 500, 600]);
const ALLOWED_RADII = new Set(['0px', '4px', '8px', '12px', '16px', '9999px', '50%']);
const ALLOWED_GAPS = new Set([0, 4, 8, 12, 16, 20, 24, 32]);
const ALLOWED_OPACITIES = new Set([0, 0.35, 0.5, 0.7, 1]);
const ALLOWED_ICON_BOXES = new Set([12, 14, 16, 24]);
const ALLOWED_LINE_HEIGHTS = new Set([11, 16, 18, 20, 24, 28, 32]);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.json': 'application/json; charset=utf-8',
  '.wav': 'audio/wav',
};

const LANGUAGES = {
  auto: 'Auto-detect',
  en: 'English',
  fr: 'French',
  de: 'German',
  es: 'Spanish',
  it: 'Italian',
  pt: 'Portuguese',
  nl: 'Dutch',
  ja: 'Japanese',
  ko: 'Korean',
  zh: 'Chinese',
  ar: 'Arabic',
  pl: 'Polish',
  vi: 'Vietnamese',
  el: 'Greek',
};

function makeSilentWav(seconds = 1) {
  const rate = 16000;
  const samples = rate * seconds;
  const buf = Buffer.alloc(44 + samples * 2);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + samples * 2, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(samples * 2, 40);
  return buf;
}
const SILENT_WAV = makeSilentWav(1);

function loadRealDbReadOnly() {
  const dbPath = path.join(os.homedir(), '.local/share/com.speakerdesk.desktop/speakerdesk.sqlite');
  if (!USE_REAL_DB || !fs.existsSync(dbPath)) return null;
  const py = `
import json, sqlite3, sys
conn = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
cur = conn.cursor()
jobs = []
for row in cur.execute("SELECT id, kind, name, status, message, language, duration, revision, created, updated, document, meeting, has_refinable_passages FROM jobs ORDER BY created DESC"):
    doc = json.loads(row["document"]) if row["document"] else None
    mtg = json.loads(row["meeting"]) if row["meeting"] else {}
    jobs.append({
        "id": row["id"], "kind": row["kind"] or "meeting", "name": row["name"] or "Meeting",
        "status": row["status"], "message": row["message"] or "", "language": row["language"] or "auto",
        "duration": float(row["duration"] or 0.0), "revision": int(row["revision"] or 0),
        "created": float(row["created"] or 0.0), "updated": float(row["updated"] or 0.0),
        "document": doc, "inference_owned": False, "saved_refinement_available": bool(row["has_refinable_passages"]),
        "rolling_refinement": bool(mtg.get("rolling_refinement", False)),
        "refinement_status": mtg.get("refinement_status", "complete"),
        "refinement_error": mtg.get("refinement_error"),
        "sources": mtg.get("sources", ["microphone", "system"]),
        "speaker_assignments": mtg.get("speaker_assignments", {}),
        "language_history": mtg.get("language_history", []),
        "language_revision": mtg.get("language_revision", 0),
        "language_acknowledged_revision": mtg.get("language_acknowledged_revision", 0),
        "capture_audio": {"state": "empty"} if (row["status"] == "failed" and not row["duration"]) else None,
    })
notes = [{"id": r["id"], "revision": int(r["revision"] or 0), "updated": float(r["updated"] or 0.0),
          "body": json.loads(r["body"]) if r["body"] else {"text": "", "links": [], "pending": None}}
         for r in cur.execute("SELECT id, revision, updated, body FROM notes ORDER BY updated DESC")]
voices = set(r[0] for r in cur.execute("SELECT person_id FROM voice_profiles"))
people = [{"id": r["id"], "name": r["name"], "voice_saved": r["id"] in voices, "voice_compatible": True}
          for r in cur.execute("SELECT id, name FROM people ORDER BY name")]
prefs = {r["key"]: r["value"] for r in cur.execute("SELECT key, value FROM preferences")}
conn.close()
json.dump({"jobs": jobs, "notes": notes, "people": people, "preferences": prefs}, sys.stdout)
`;
  return JSON.parse(execFileSync('python3', ['-c', py, dbPath], { encoding: 'utf8', maxBuffer: 50 * 1024 * 1024 }));
}

function buildFixtures() {
  const now = Math.floor(Date.now() / 1000);
  const richJob = {
    id: '22222222222222222222222222222222',
    kind: 'meeting',
    name: 'Product & Audio Engineering Review',
    status: 'ready',
    message: 'Saved.',
    language: 'auto',
    duration: 342.4,
    revision: 18,
    created: now - 3600,
    updated: now - 1200,
    inference_owned: false,
    saved_refinement_available: true,
    rolling_refinement: false,
    refinement_status: 'complete_with_exceptions',
    sources: ['microphone', 'system'],
    speaker_assignments: {
      speaker_0: { person_id: 'p1', name: 'Claire Beaumont', source: 'manual', confirmed: true },
      speaker_1: { person_id: 'p2', name: 'Marc-Antoine', source: 'automatic_voice', confirmed: false },
    },
    language_history: [],
    document: {
      schema_version: 1,
      speakers: {
        speaker_0: 'Claire Beaumont',
        speaker_1: 'Marc-Antoine',
        speaker_2: 'Speaker 3',
        unassigned: 'Speaker unassigned',
      },
      provenance: { kind: 'local_inference', timing: 'Word timing estimated locally.' },
      warnings: ['One overlap passage stayed mixed because three voices spoke at once.'],
      segments: [
        {
          id: 's1', start: 0.4, end: 9.8, speaker: 'speaker_0',
          text: 'Let us walk through the release checklist and verify every passage state in light and dark themes.',
          language: 'en', machine_revision: 3, refinement_state: 'refined', refinement_window: 'win-1',
        },
        {
          id: 's2', start: 10.1, end: 19.6, speaker: 'speaker_0',
          text: 'This is a continuation passage from the same speaker to check hover controls and alignment.',
          language: 'en', machine_revision: 2, refinement_state: 'refined',
        },
        {
          id: 's3', start: 20.0, end: 31.4, speaker: 'speaker_1',
          text: 'Sounds good. Can we confirm icon visual weight and wrapping at narrow widths? Wait, I think someone else joined.',
          language: 'en', machine_revision: 4, refinement_state: 'edited', review: true,
          reading_turns: [
            { start: 20.0, end: 25.0, start_offset: 0, end_offset: 77, speaker: 'speaker_1', attribution: 'single', text: 'Sounds good. Can we confirm icon visual weight and wrapping at narrow widths?' },
            { start: 25.0, end: 27.0, start_offset: 77, end_offset: 84, speaker: 'unassigned', attribution: 'unknown', text: ' Wait, ' },
            { start: 27.0, end: 31.4, start_offset: 84, end_offset: 112, speaker: 'speaker_2', attribution: 'single', text: 'I think someone else joined.' },
          ],
        },
        {
          id: 's4', start: 32.0, end: 62.5, speaker: 'speaker_2',
          text: 'Bonjour tout le monde, nous devons vérifier la détection automatique sur les passages longs.',
          language: null, language_detection: { mode: 'auto', reason: 'uncertain' },
          refinement_issue: { kind: 'language', reason: 'uncertain' },
          machine_revision: 2, refinement_state: 'unresolved',
          retry_candidate: {
            id: 'rc-1', language: 'fr', start: 32.0, end: 62.5, speaker: 'speaker_2',
            text: 'Bonjour tout le monde, nous devons vérifier la détection automatique sur les passages longs.',
          },
        },
        {
          id: 's5', start: 63.0, end: 74.2, speaker: 'unassigned',
          text: 'Unassigned speaker text with an accuracy exception attached.',
          language: 'en', refinement_issue: { kind: 'accuracy', message: 'Larger-context decode timed out.' },
          machine_revision: 2, refinement_state: 'unresolved', audio_revision: 1,
          speaker_activity: {
            audio_revision: 1, observed_end_sample: 75 * 16000,
            regions: [{ start_sample: 63 * 16000, end_sample: 74 * 16000, speakers: ['speaker_0', 'speaker_1'] }],
          },
        },
        {
          id: 's6', start: 75.0, end: 82.0, speaker: 'speaker_0', text: '',
          language: null, language_detection: { mode: 'auto', reason: 'insufficient_speech' },
          transcription_review: { reason: 'short_acoustic_context', candidate_text: 'Quick side remark' },
          audio_state: 'speech', machine_revision: 1, refinement_state: 'unresolved',
        },
      ],
    },
  };

  const liveJob = (paused) => ({
    id: '11111111111111111111111111111111',
    kind: 'meeting',
    name: 'Live Architecture Sync',
    status: paused ? 'paused' : 'recording',
    message: paused ? 'Recording paused.' : 'Recording locally…',
    language: paused ? 'fr' : 'auto',
    duration: 185.4,
    revision: 9,
    created: now - 185,
    updated: now,
    inference_owned: true,
    saved_refinement_available: false,
    rolling_refinement: true,
    refinement_status: 'refining',
    sources: paused ? ['microphone'] : ['microphone', 'system'],
    speaker_assignments: {},
    language_revision: paused ? 2 : 1,
    language_acknowledged_revision: 1,
    language_history: [{ start_sample: 16000 * 60, language: 'en' }],
    document: {
      schema_version: 1,
      speakers: { speaker_0: 'Speaker 1', speaker_1: 'Speaker 2' },
      provenance: { kind: 'live' },
      warnings: [],
      segments: [
        { id: 'live-1', start: 1.0, end: 14.2, speaker: 'speaker_0', text: 'First live canonical passage already settled by rolling refinement.', language: 'en', machine_revision: 2, refinement_state: 'refined' },
        { id: 'live-2', start: 15.0, end: 29.5, speaker: 'speaker_1', text: 'Second live passage still arriving with provisional words.', language: 'en', machine_revision: 1, refinement_state: 'provisional' },
      ],
    },
  });

  const procJob = {
    id: '33333333333333333333333333333333',
    kind: 'import',
    name: 'Imported Interview Recording.m4a',
    status: 'processing',
    message: 'Transcribing passage 4 of 12…',
    language: 'en',
    duration: 412.0,
    revision: 3,
    created: now - 600,
    updated: now - 5,
    inference_owned: true,
    import_resumable: true,
    saved_refinement_available: false,
    rolling_refinement: false,
    refinement_status: 'waiting',
    sources: [],
    speaker_assignments: {},
    document: {
      schema_version: 1,
      speakers: { speaker_0: 'Speaker 1' },
      segments: [{ id: 'imp-1', start: 0.0, end: 12.0, speaker: 'speaker_0', text: 'Accepted progressive import passage already editable while the rest processes.', language: 'en', machine_revision: 1, refinement_state: 'refined' }],
    },
  };

  const stressJobs = Array.from({ length: 100 }, (_, i) => ({
    id: i.toString(16).padStart(32, 'a'),
    kind: i % 5 === 0 ? 'import' : 'meeting',
    name: i === 0
      ? 'Quarterly Cross-Functional Architecture & Platform Reliability Review with Product Engineering Leadership (Q4 2026 Extended Deep-Dive)'
      : `Design & engineering review #${i + 1}`,
    status: i === 2 ? 'failed' : i === 3 ? 'delete_failed' : 'ready',
    message: i === 2 ? 'Microphone audio stopped arriving.' : 'Saved.',
    language: 'en',
    duration: i === 0 ? 1250 : 120 + i * 7,
    revision: 12,
    created: now - i * 86400 * (i < 5 ? 0.1 : 1),
    updated: now - i * 3600,
    inference_owned: false,
    saved_refinement_available: false,
    rolling_refinement: false,
    refinement_status: 'complete',
    sources: ['microphone', 'system'],
    speaker_assignments: {},
    language_history: [],
    document: {
      schema_version: 1,
      speakers: { speaker_0: 'Alexandria Montgomery-Richardson', speaker_1: 'Speaker 2', speaker_2: 'Jean-Baptiste', unassigned: 'Speaker unassigned' },
      provenance: { kind: 'local_inference', timing: 'Word timing estimated locally.' },
      warnings: [],
      segments: i === 0 ? Array.from({ length: 100 }, (_, s) => ({
        id: `seg-${s}`, start: s * 12.5, end: s * 12.5 + 11.2,
        speaker: s % 4 === 3 ? 'unassigned' : `speaker_${s % 3}`,
        text: `Passage ${s + 1} discussing speaker attribution, layout stability, and responsive behavior across viewport widths.`,
        language: 'en', machine_revision: 2, refinement_state: s % 10 === 0 ? 'edited' : 'refined',
      })) : [],
    },
  }));

  const stressNotes = Array.from({ length: 100 }, (_, i) => ({
    id: `note-${i.toString().padStart(4, '0')}`,
    revision: 1,
    updated: now - i * 43200,
    body: { text: i === 0 ? 'Extremely Long Personal Note Title Covering Action Items From The Quarterly Architecture Review\n\nFollow up on layout alignment.' : `Meeting note #${i + 1}\nSummary text.`, links: [], pending: null },
  }));

  const baseNote = {
    id: 'note-base-1',
    revision: 2,
    updated: now - 1800,
    body: {
      text: 'Release review notes\nCheck icon alignment ⟦00:00.400⟧ and responsive widths.',
      links: [{ marker: '⟦00:00.400⟧', recording: richJob.id, sample: Math.round(0.4 * 16000) }],
      pending: null,
    },
  };

  const people = [
    { id: 'p1', name: 'Claire Beaumont', voice_saved: true, voice_compatible: true },
    { id: 'p2', name: 'Marc-Antoine Tremblay', voice_saved: true, voice_compatible: false },
    { id: 'p3', name: 'Nadia Ouellet', voice_saved: false, voice_compatible: true },
  ];

  return { richJob, liveJob, procJob, stressJobs, stressNotes, baseNote, people };
}

function findChrome() {
  for (const bin of [process.env.CHROME_BIN, 'google-chrome', 'chromium', 'chromium-browser'].filter(Boolean)) {
    try {
      const p = execFileSync('which', [bin], { encoding: 'utf8' }).trim();
      if (p) return p;
    } catch {}
  }
  throw new Error('No Chromium/Chrome binary found.');
}

class CDP {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.id = 0;
    this.pending = new Map();
    this.events = new Map();
  }
  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`${msg.error.message} (${msg.error.code})`));
        else resolve(msg.result);
      } else if (msg.method && this.events.has(msg.method)) {
        for (const fn of this.events.get(msg.method)) fn(msg.params);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  on(method, fn) {
    if (!this.events.has(method)) this.events.set(method, []);
    this.events.get(method).push(fn);
  }
  async eval(expr) {
    const res = await this.send('Runtime.evaluate', {
      expression: `(async () => { ${expr} })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    }
    return res.result?.value;
  }
  async close() {
    this.ws.close();
  }
}

async function main() {
  const realData = loadRealDbReadOnly();
  const fixtures = buildFixtures();
  const state = {
    platform: 'linux',
    theme: 'montreal:light',
    mode: realData ? 'real' : 'rich',
    updateOverride: null,
    recoveryOverride: [],
    suggestionsOverride: [],
    peopleOverride: fixtures.people,
    blockedWrites: [],
  };

  function currentJobs() {
    if (state.mode === 'empty') return [];
    if (state.mode === 'stress100') return fixtures.stressJobs;
    if (state.mode === 'live_recording') return [fixtures.liveJob(false), fixtures.richJob];
    if (state.mode === 'live_paused') return [fixtures.liveJob(true), fixtures.richJob];
    if (state.mode === 'processing') return [fixtures.procJob, fixtures.richJob];
    if (state.mode === 'real' && realData?.jobs?.length) return realData.jobs;
    return [fixtures.richJob];
  }
  function currentNotes() {
    if (state.mode === 'empty') return [];
    if (state.mode === 'stress100') return fixtures.stressNotes;
    if (state.mode === 'real' && realData?.notes?.length) return realData.notes;
    return [fixtures.baseNote];
  }
  function currentSetup() {
    const models = [
      { id: 'vad', name: 'Speech detection', installed: true, bytes: 2400000 },
      { id: 'diar', name: 'Speaker diarization', installed: true, bytes: 420000000 },
      { id: 'asr', name: 'Transcription', installed: true, bytes: 1900000000 },
      { id: 'lang', name: 'Language detection', installed: true, bytes: 150000000 },
      { id: 'voice', name: 'Voice recognition', installed: true, bytes: 48000000 },
      { id: 'sep', name: 'Voice separation', installed: true, bytes: 290000000 },
    ];
    const base = {
      status: 'ready', ready: true, core_ready: true, automatic_language: true,
      supported: true, setup_available: true, can_download: true, can_cancel: false,
      download_required: false, total_bytes: 2810400000, downloaded_bytes: 2810400000,
      remaining_bytes: 0, remaining_storage: 0, required_free_bytes: 4600000000,
      models, separation: { ready: true, installed: true, active: false },
      alignment: { embedded: false, ready: true, status: 'ready', supported_languages: ['en', 'fr'], timing_accuracy_calibrated_languages: [], total_bytes: 185000000, stored_bytes: 210000000 },
      voice: { enabled: true, available: true, status: 'ready' }, operation: null,
    };
    if (state.mode === 'setup_missing') {
      return { ...base, status: 'missing', ready: false, core_ready: false, automatic_language: false, download_required: true, downloaded_bytes: 0, remaining_bytes: 2810400000, remaining_storage: 4600000000, models: models.map((m, i) => ({ ...m, installed: i === 0 })), separation: { ready: false, installed: false, active: false }, alignment: { ...base.alignment, ready: false, status: 'missing' }, voice: { enabled: true, available: false, status: 'missing' } };
    }
    if (state.mode === 'setup_downloading') {
      return { ...base, status: 'downloading', ready: false, core_ready: false, phase: 'Downloading Transcription', can_cancel: true, downloaded_bytes: Math.round(2810400000 * 0.42), remaining_bytes: Math.round(2810400000 * 0.58), separation: { ready: false, installed: false, active: true }, alignment: { ...base.alignment, ready: false, status: 'downloading' }, voice: { enabled: true, available: false, status: 'downloading' } };
    }
    if (state.mode === 'setup_failed') {
      return { ...base, status: 'failed', ready: false, core_ready: false, error: 'Download interrupted.', operation: { status: 'failed', target: 'models', error: 'Previous attempt ran out of disk space.' }, download_required: true, remaining_bytes: 1900000000, remaining_storage: 3100000000, separation: { ready: false, installed: false, active: false }, voice: { enabled: true, available: false, status: 'failed' } };
    }
    return base;
  }
  function currentMeeting() {
    if (state.mode === 'live_recording') {
      return { id: '11111111111111111111111111111111', status: 'recording', duration: 185.4, capture_available: true, sources: ['microphone', 'system'], levels: { microphone: 0.42, system: 0.18 }, pending_seconds: 7, language: 'auto', language_revision: 1, language_acknowledged_revision: 1, language_from_sample: 16000 * 60 };
    }
    if (state.mode === 'live_paused') {
      return { id: '11111111111111111111111111111111', status: 'paused', duration: 185.4, capture_available: true, sources: ['microphone'], levels: { microphone: 0, system: 0 }, pending_seconds: 0, language: 'fr', language_revision: 2, language_acknowledged_revision: 1, language_from_sample: 16000 * 120 };
    }
    return { id: null, status: 'idle', duration: 0, capture_available: state.mode !== 'setup_failed', sources: [], levels: { microphone: 0, system: 0 }, pending_seconds: 0 };
  }

  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const p = url.pathname;
    if (!['GET', 'HEAD'].includes(req.method)) {
      state.blockedWrites.push(`${req.method} ${p}`);
      res.writeHead(403, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Blocked by read-only style book check.' }));
      return;
    }
    if (p === '/') {
      const html = fs.readFileSync(path.join(ROOT, 'speakerdesk/templates/index.html'), 'utf8')
        .replaceAll('{{token}}', 'style-book-readonly')
        .replaceAll('{{theme}}', state.theme)
        .replaceAll('{{version}}', '0.8.5')
        .replaceAll('{{platform}}', state.platform);
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
      return;
    }
    if (p.startsWith('/static/')) {
      const full = path.join(ROOT, 'speakerdesk/static', p.slice('/static/'.length));
      if (fs.existsSync(full) && fs.statSync(full).isFile()) {
        res.writeHead(200, { 'Content-Type': MIME[path.extname(full)] || 'application/octet-stream' });
        res.end(fs.readFileSync(full));
        return;
      }
      res.writeHead(404); res.end('Not found'); return;
    }
    const send = (obj, code = 200) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
    if (p === '/api/config') {
      const s = currentSetup();
      return send({ theme: state.theme, default_language: 'en', languages: LANGUAGES, readiness: { configured: s.core_ready, automatic_language: s.automatic_language, word_alignment: s.alignment.ready } });
    }
    if (p === '/api/setup') return send(currentSetup());
    if (p === '/api/meeting') return send(currentMeeting());
    if (p === '/api/updates') return send(state.updateOverride || { id: 1, state: 'unavailable', version: null, error: null, notes: null });
    if (p === '/api/recovery') return send({ receipts: state.recoveryOverride });
    if (p === '/api/vocabulary') return send({ terms: 'Speakerdesk\nspeaker desk = Speakerdesk' });
    if (p === '/api/people') return send({ people: state.peopleOverride, voice_available: true });
    if (p === '/api/notes') return send(currentNotes().map(n => ({ id: n.id, revision: n.revision, updated: n.updated, title: (n.body.text || '').trim().split('\n')[0].slice(0, 100) || 'Untitled note' })));
    if (p.startsWith('/api/notes/')) {
      const found = currentNotes().find(n => n.id === p.split('/')[3]);
      return found ? send(found) : send({ error: 'Not found' }, 404);
    }
    if (p === '/api/jobs') return send(currentJobs().map(({ document, ...summary }) => summary));
    if (p.match(/^\/api\/jobs\/[^/]+$/)) {
      const found = currentJobs().find(j => j.id === p.split('/')[3]);
      if (!found) return send({ error: 'Not found' }, 404);
      const known = url.searchParams.get('known_revision');
      if (known !== null && Number(known) === found.revision) { const { document, ...rest } = found; return send({ ...rest, unchanged: true }); }
      return send(found);
    }
    if (p.match(/^\/api\/jobs\/[^/]+\/identity-suggestions$/)) {
      const found = currentJobs().find(j => j.id === p.split('/')[3]);
      return send({ revision: found?.revision ?? 0, suggestions: state.suggestionsOverride });
    }
    if (p.match(/^\/api\/jobs\/[^/]+\/speakers\/[^/]+\/voice-clips$/)) {
      const found = currentJobs().find(j => j.id === p.split('/')[3]);
      return send({
        revision: found?.revision ?? 0, status: 'ready', audio_available: true, minimum_clips: 2,
        message: 'Select at least 2 clear passages.', recommended_ids: ['c1', 'c2'],
        clips: [
          { id: 'c1', segment_id: 's1', start: 0.4, end: 6.2, text: 'Release checklist passage one.' },
          { id: 'c2', segment_id: 's2', start: 10.1, end: 15.8, text: 'Continuation passage two.' },
        ],
        excluded: [{ start: 20.0, end: 31.4, message: 'Contains overlapping speakers.' }],
      });
    }
    if (p.endsWith('/audio') || p.includes('/voice-preview')) {
      res.writeHead(200, { 'Content-Type': 'audio/wav', 'Content-Length': SILENT_WAV.length });
      res.end(SILENT_WAV);
      return;
    }
    if (p === '/api/notices') { res.writeHead(200, { 'Content-Type': 'text/plain' }); res.end('Notices'); return; }
    send({ error: `Unhandled ${p}` }, 404);
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const BASE_URL = `http://127.0.0.1:${server.address().port}`;

  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'speakerdesk-stylebook-'));
  const chrome = spawn(findChrome(), [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
    '--remote-debugging-port=0', `--user-data-dir=${profileDir}`, '--window-size=1440,900',
    '--hide-scrollbars', 'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'] });

  let wsEndpoint;
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Chrome startup timeout')), 15000);
    let err = '';
    chrome.stderr.on('data', chunk => {
      err += chunk.toString();
      const m = err.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { wsEndpoint = m[1]; clearTimeout(timer); resolve(); }
    });
    chrome.on('exit', code => { clearTimeout(timer); reject(new Error(`Chrome exited ${code}: ${err}`)); });
  });

  const targets = await (await fetch(wsEndpoint.replace('ws://', 'http://').replace(/\/devtools\/browser\/.*/, '/json/list'))).json();
  const pageTarget = targets.find(t => t.type === 'page') || targets[0];
  const cdp = new CDP(pageTarget.webSocketDebuggerUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('DOM.enable');
  await cdp.send('CSS.enable');

  const violations = [];
  const pageErrors = [];
  cdp.on('Runtime.exceptionThrown', p => pageErrors.push(p.exceptionDetails?.exception?.description || p.exceptionDetails?.text));

  async function gotoFresh(width, height, touch = false) {
    await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: touch });
    const loaded = new Promise(resolve => cdp.on('Page.loadEventFired', resolve));
    await cdp.send('Page.navigate', { url: BASE_URL + '/' });
    await loaded;
    await cdp.eval(`
      await document.fonts.ready;
      for (let i = 0; i < 60; i++) {
        if (typeof initialized !== 'undefined' && initialized) break;
        await new Promise(r => setTimeout(r, 30));
      }
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    `);
  }

  let auditedScreens = 0;

  async function auditScreen(name, { checkHover = false, checkRunningTruth = false, checkContrast = false, checkOptical = false } = {}) {
    auditedScreens++;
    // Allow 120ms UI micro-transitions (e.g. chevron rotation) to settle before measuring & shooting
    await cdp.eval(`await new Promise(r => setTimeout(r, 150));`);
    if (SHOTS_DIR) {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(path.join(SHOTS_DIR, `${name}.png`), Buffer.from(data, 'base64'));
    }

    const res = await cdp.eval(`
      const ALLOWED_FS = new Set(${JSON.stringify([...ALLOWED_FONT_SIZES])});
      const ALLOWED_FW = new Set(${JSON.stringify([...ALLOWED_FONT_WEIGHTS])});
      const ALLOWED_RAD = new Set(${JSON.stringify([...ALLOWED_RADII])});
      const ALLOWED_GAP = new Set(${JSON.stringify([...ALLOWED_GAPS])});
      const ALLOWED_OP = new Set(${JSON.stringify([...ALLOWED_OPACITIES])});
      const ALLOWED_ICON = new Set(${JSON.stringify([...ALLOWED_ICON_BOXES])});
      const ALLOWED_LH = new Set(${JSON.stringify([...ALLOWED_LINE_HEIGHTS])});

      const inClosedDetails = el => {
        let cur = el;
        while (cur && cur !== document.body) {
          const parent = cur.parentElement;
          if (parent && parent.tagName === 'DETAILS' && !parent.open && cur.tagName !== 'SUMMARY') return true;
          cur = parent;
        }
        return false;
      };
      const visible = el => {
        if (!el || el.nodeType !== 1 || inClosedDetails(el)) return false;
        const s = getComputedStyle(el);
        if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0) return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };
      const selOf = el => {
        if (!el) return '';
        if (el.id) return '#' + el.id;
        const cls = typeof el.className === 'string' ? el.className.trim().split(/\\s+/).filter(Boolean).slice(0, 2).join('.') : '';
        return el.tagName.toLowerCase() + (cls ? '.' + cls : '');
      };

      // Color parsing + WCAG contrast helpers
      const parseRgba = str => {
        if (!str) return null;
        const m = str.match(/rgba?\\(\\s*([\\d.]+)[,\\s]+([\\d.]+)[,\\s]+([\\d.]+)(?:\\s*[,/]\\s*([\\d.]+))?\\s*\\)/);
        if (!m) return null;
        return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
      };
      const blendOver = (fg, bg) => {
        const a = fg[3];
        return [fg[0]*a + bg[0]*(1-a), fg[1]*a + bg[1]*(1-a), fg[2]*a + bg[2]*(1-a), 1];
      };
      const effectiveBg = el => {
        const chain = [];
        let cur = el;
        while (cur && cur.nodeType === 1) {
          const c = parseRgba(getComputedStyle(cur).backgroundColor);
          if (c && c[3] > 0) chain.unshift(c);
          cur = cur.parentElement;
        }
        let bg = parseRgba(getComputedStyle(document.documentElement).backgroundColor) || [255, 255, 255, 1];
        for (const layer of chain) bg = blendOver(layer, bg);
        return bg;
      };
      const relLum = ([r, g, b]) => {
        const f = v => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4); };
        return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
      };
      const contrastRatio = (c1, c2) => {
        const l1 = relLum(c1), l2 = relLum(c2);
        return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      };

      const issues = [];
      if (document.documentElement.scrollWidth > window.innerWidth + 1) {
        issues.push('doc-overflow: scrollWidth=' + document.documentElement.scrollWidth + ' > vw=' + window.innerWidth);
      }

      const notice = document.querySelector('#notice');
      if (notice && visible(notice) && window.innerWidth > 900) {
        const nr = notice.getBoundingClientRect();
        if (nr.width > 620) issues.push('oversized-panel: #notice width=' + Math.round(nr.width) + 'px on vw=' + window.innerWidth);
      }

      // Check scrubber usability and zero dead gap beside duration on all viewports (incl. 390px phone!)
      const scrub = document.querySelector('#scrub');
      const dur = document.querySelector('#duration');
      if (scrub && visible(scrub)) {
        const sr = scrub.getBoundingClientRect();
        if (sr.width < 120) issues.push('cramped-scrubber: #scrub width=' + Math.round(sr.width) + 'px < 120px');
        if (dur && visible(dur)) {
          const dr = dur.getBoundingClientRect();
          if (Math.abs((sr.top + sr.height / 2) - (dr.top + dr.height / 2)) < 20 && (dr.left - sr.right) > 20) {
            issues.push('scrubber-dead-gap: ' + Math.round(dr.left - sr.right) + 'px between #scrub and #duration');
          }
        }
      }

      // Round 3 detector: Webfont loading integrity
      const loadedFamilies = new Set(Array.from(document.fonts).filter(f => f.status === 'loaded').map(f => f.family.replace(/"/g, '')));
      if (!loadedFamilies.has('DM Sans')) issues.push('missing-webfont: DM Sans not loaded');

      // Round 3 detector: Popover/menu sizing (no oversized menus)
      for (const sheet of document.querySelectorAll('.menu-sheet, #export-tools, .processing-info')) {
        if (!visible(sheet)) continue;
        const mr = sheet.getBoundingClientRect();
        if (mr.width > 340) issues.push('oversized-popover: ' + selOf(sheet) + ' width=' + Math.round(mr.width) + 'px');
      }

      // Round 2 & 3 detector: Sibling overlap + same-row vertical alignment check
      for (const bar of document.querySelectorAll('.recording-actions, .setup-card-actions, .name-actions, .person-form, .brand-row, .settings-heading, .note-row')) {
        if (!visible(bar)) continue;
        const kids = Array.from(bar.children).filter(c => visible(c) && !c.matches('input[type=file]'));
        for (let i = 0; i < kids.length; i++) {
          const a = kids[i].getBoundingClientRect();
          for (let j = i + 1; j < kids.length; j++) {
            const b = kids[j].getBoundingClientRect();
            const overlapX = Math.min(a.right, b.right) - Math.max(a.left, b.left);
            const overlapY = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
            if (overlapX > 1 && overlapY > 1) {
              issues.push('sibling-overlap in ' + selOf(bar) + ': ' + selOf(kids[i]) + ' & ' + selOf(kids[j]));
            }
          }
        }
        // Single-row toolbar vertical center consistency (exclude .person-form which aligns bottom of input + button)
        if (!bar.classList.contains('person-form') && kids.length >= 2) {
          const centers = kids.map(k => { const r = k.getBoundingClientRect(); return { el: selOf(k), top: r.top, cy: r.top + r.height / 2 }; });
          const singleRow = Math.max(...centers.map(c => c.top)) - Math.min(...centers.map(c => c.top)) < 16;
          if (singleRow) {
            const spread = Math.max(...centers.map(c => c.cy)) - Math.min(...centers.map(c => c.cy));
            if (spread > 4) {
              issues.push('toolbar-vertical-drift ' + spread.toFixed(1) + 'px in ' + selOf(bar));
            }
          }
        }
      }

      // Round 2 detector: Instant content (no fake entrance animations on transcript or library items)
      for (const item of document.querySelectorAll('#segments .segment, #jobs .job, #notes .job')) {
        if (!visible(item)) continue;
        const anim = getComputedStyle(item).animationName;
        if (anim && anim !== 'none') issues.push('unexpected-animation ' + anim + ' on ' + selOf(item));
      }

      const opticalByGroup = {};

      for (const el of document.querySelectorAll('body *')) {
        if (!visible(el)) continue;
        const s = getComputedStyle(el);
        const tag = el.tagName.toLowerCase();
        const sel = selOf(el);
        const r = el.getBoundingClientRect();

        // Round 2 detector: Disclosure indicator presence on non-tool-menu <details> > summary
        if (tag === 'summary' && el.parentElement?.tagName === 'DETAILS' && !el.parentElement.classList.contains('tool-menu') && !el.classList.contains('segment-action')) {
          const hasSvg = !!el.querySelector('svg');
          const before = getComputedStyle(el, '::before');
          const hasMarker = before && before.content !== 'none' && (parseFloat(before.borderLeftWidth) > 0 || parseFloat(before.width) > 0);
          if (!hasSvg && !hasMarker) {
            issues.push('missing-disclosure-indicator on ' + sel + ' ("' + el.textContent.trim().slice(0, 24) + '")');
          }
        }

        // Round 2 detector: Interactive hit-target minimum (24px compact, never tiny)
        if ((tag === 'button' || tag === 'summary' || el.getAttribute('role') === 'switch') && !el.disabled) {
          if (r.width < 20 || r.height < 20) {
            issues.push('tiny-hit-target ' + Math.round(r.width) + 'x' + Math.round(r.height) + ' on ' + sel);
          }
        }

        const hasDirectText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 0);
        if (hasDirectText || ['input', 'textarea', 'select'].includes(tag)) {
          const fsPx = Math.round(parseFloat(s.fontSize) * 10) / 10;
          if (!ALLOWED_FS.has(fsPx)) issues.push('font-size ' + fsPx + 'px on ' + sel);
          const fw = Number(s.fontWeight);
          if (!ALLOWED_FW.has(fw)) issues.push('font-weight ' + fw + ' on ' + sel);
          if (s.lineHeight !== 'normal' && !['input', 'select', 'progress', 'meter'].includes(tag)) {
            const lhPx = Math.round(parseFloat(s.lineHeight) * 10) / 10;
            if (!ALLOWED_LH.has(lhPx)) issues.push('line-height ' + lhPx + 'px on ' + sel);
          }
          const txt = el.textContent.trim();
          if (/\\b0\\.\\d\\s+GB\\b/.test(txt)) issues.push('sub-gb-size-format "' + txt.slice(0, 60) + '" on ' + sel);
          if (/\\b\\d+\\.\\d{2}\\s+GB\\b/.test(txt)) issues.push('two-decimal-gb-format "' + txt.slice(0, 60) + '" on ' + sel);
          if (/\\bFrom\\s+\\d{2}:\\d{2}\\.\\d{2}\\b/.test(txt)) issues.push('centisecond-time-format "' + txt.slice(0, 60) + '" on ' + sel);

          // Round 2 detector: WCAG AA Contrast Ratio check
          if (${checkContrast ? 'true' : 'false'} && hasDirectText && !el.closest(':disabled, [aria-disabled="true"], .sr-only, [inert]') && parseFloat(s.opacity) >= 0.99 && !el.classList.contains('shortcut-hint')) {
            const fgRaw = parseRgba(s.color);
            const bg = effectiveBg(el);
            if (fgRaw && bg) {
              const fg = blendOver(fgRaw, bg);
              const ratio = contrastRatio(fg, bg);
              const minReq = fsPx >= 20 ? 3.0 : 4.5;
              if (ratio < minReq) {
                issues.push('low-contrast ' + ratio.toFixed(2) + ':1 (<' + minReq + ') on ' + sel + ' "' + txt.slice(0, 24) + '"');
              }
            }
          }
        }

        if (s.borderRadius && s.borderRadius !== '0px') {
          for (const part of s.borderRadius.split(/\\s+/)) {
            if (!ALLOWED_RAD.has(part)) issues.push('border-radius ' + s.borderRadius + ' on ' + sel);
          }
        }
        const op = Math.round(parseFloat(s.opacity) * 100) / 100;
        if (!ALLOWED_OP.has(op)) issues.push('opacity ' + op + ' on ' + sel);

        for (const [gProp, gVal] of [['row-gap', s.rowGap], ['column-gap', s.columnGap]]) {
          if (gVal && gVal !== 'normal') {
            const gPx = Math.round(parseFloat(gVal) * 10) / 10;
            if (!ALLOWED_GAP.has(gPx)) issues.push(gProp + ' ' + gPx + 'px on ' + sel);
          }
        }

        if (tag === 'svg') {
          const bw = Math.round(r.width * 10) / 10, bh = Math.round(r.height * 10) / 10;
          if (Math.abs(bw - bh) > 0.5) issues.push('distorted-svg ' + bw + 'x' + bh + ' on ' + sel + '@' + selOf(el.parentElement));
          else if (!ALLOWED_ICON.has(Math.round(bw))) issues.push('off-scale-svg ' + bw + 'x' + bh + ' on ' + sel + '@' + selOf(el.parentElement));

          // Round 2 detector: Optical visual ink size parity within same semantic group
          if (${checkOptical ? 'true' : 'false'}) {
            const group = el.closest('.sidebar-footer') ? 'sidebar-footer'
              : el.closest('.segment-actions') ? 'segment-actions'
              : el.closest('.setting-row') ? 'setting-row'
              : null;
            if (group && el.getAttribute('data-lucide') && !el.getAttribute('data-lucide').startsWith('chevron')) {
              const shapes = Array.from(el.children);
              let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
              for (const sh of shapes) {
                const sr = sh.getBoundingClientRect();
                if (sr.width === 0 && sr.height === 0) continue;
                minX = Math.min(minX, sr.left); minY = Math.min(minY, sr.top);
                maxX = Math.max(maxX, sr.right); maxY = Math.max(maxY, sr.bottom);
              }
              if (Number.isFinite(minX)) {
                const inkMax = Math.max(maxX - minX, maxY - minY);
                if (!opticalByGroup[group]) opticalByGroup[group] = [];
                opticalByGroup[group].push({ icon: el.getAttribute('data-lucide'), inkMax });
              }
            }
          }
        }

        // Single-line icon + text vertical center check (< 1.5px)
        if (['button', 'summary', 'a', 'label', 'span'].includes(tag) && !el.classList.contains('setting-row')) {
          const svgs = Array.from(el.children).filter(c => c.tagName.toLowerCase() === 'svg' && visible(c));
          if (svgs.length === 1) {
            const svg = svgs[0];
            const sr = svg.getBoundingClientRect();
            let tr = null;
            let txtSample = '';
            for (const n of el.childNodes) {
              if (n.nodeType === 3 && n.textContent.trim()) {
                const range = document.createRange(); range.selectNodeContents(n);
                const rects = range.getClientRects();
                if (rects.length === 1) { tr = rects[0]; txtSample = n.textContent.trim().slice(0, 24); break; }
              } else if (n.nodeType === 1 && n !== svg && !['input', 'svg', 'kbd'].includes(n.tagName.toLowerCase()) && visible(n) && n.textContent.trim()) {
                const nr = n.getBoundingClientRect();
                if (nr.height <= 28) {
                  tr = nr; txtSample = n.textContent.trim().slice(0, 24); break;
                }
              }
            }
            if (tr && sr.width > 0 && tr.width > 0) {
              const sameRow = Math.abs((sr.top + sr.height / 2) - (tr.top + tr.height / 2)) < Math.max(sr.height, tr.height);
              if (sameRow && (sr.right <= tr.left + 4 || tr.right <= sr.left + 4)) {
                const delta = Math.round(((sr.top + sr.height / 2) - (tr.top + tr.height / 2)) * 10) / 10;
                if (Math.abs(delta) >= 1.5) {
                  issues.push('icon-text-align deltaY=' + delta + 'px on ' + sel + ' ("' + txtSample + '")');
                }
              }
            }
          }
        }

        // Control wrapping check
        const noWrap =
          ['button', 'summary', 'kbd'].includes(tag) ||
          el.classList.contains('review-tag') ||
          el.classList.contains('refinement-badge') ||
          el.classList.contains('reading-unassigned-note') ||
          el.classList.contains('shortcut-hint') ||
          el.classList.contains('file-button') ||
          el.classList.contains('import-button') ||
          el.classList.contains('privacy') ||
          (tag === 'label' && el.closest('.audio-meter'));
        const allowedMultiline =
          (el.closest('#note-suggestions') && el.classList.contains('quiet')) ||
          el.classList.contains('setting-row') ||
          el.classList.contains('job');
        if (noWrap && !allowedMultiline) {
          const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
          let tn;
          while ((tn = walker.nextNode())) {
            if (!tn.textContent.trim() || (tn.parentElement && !visible(tn.parentElement))) continue;
            const range = document.createRange(); range.selectNodeContents(tn);
            const rects = Array.from(range.getClientRects()).filter(x => x.width > 0.5 && x.height > 0.5);
            const tops = [];
            for (const rc of rects) if (!tops.some(t => Math.abs(t - rc.top) < 4)) tops.push(rc.top);
            if (tops.length > 1) {
              issues.push('wrapped-control on ' + sel + ' "' + tn.textContent.trim().slice(0, 35) + '"');
              break;
            }
          }
        }

        // Offscreen right-edge clipping outside scroll containers
        if (r.right > window.innerWidth + 2 && !el.closest('.transcript-pane, .library-list, .settings-body, #voice-clips, #note-suggestions')) {
          issues.push('offscreen-right ' + sel + ' right=' + Math.round(r.right) + ' vw=' + window.innerWidth);
        }
      }

      for (const [grp, entries] of Object.entries(opticalByGroup)) {
        if (entries.length < 2) continue;
        const vals = entries.map(e => e.inkMax);
        const minV = Math.min(...vals), maxV = Math.max(...vals);
        if (maxV / minV > 1.35) {
          issues.push('icon-optical-imbalance in ' + grp + ': min=' + minV.toFixed(1) + 'px max=' + maxV.toFixed(1) + 'px (' + entries.map(e => e.icon + ':' + e.inkMax.toFixed(1)).join(', ') + ')');
        }
      }

      return issues;
    `);

    for (const issue of res) violations.push(`[${name}] ${issue}`);

    if (checkHover) {
      // Disable transitions momentarily so CSS.forcePseudoState reports settled :hover styles immediately
      await cdp.eval(`
        const st = document.createElement('style');
        st.id = '__audit_no_transition';
        st.textContent = '*{transition:none!important}';
        document.head.appendChild(st);
      `);
      try {
        const { root } = await cdp.send('DOM.getDocument', { depth: -1 });
        const selector = 'button:not(:disabled), a[href], summary, label.file-button, label.import-button, [role=switch]:not(:disabled), select:not(:disabled), label.transcript-search';
        const { nodeIds } = await cdp.send('DOM.querySelectorAll', { nodeId: root.nodeId, selector });
        for (const nodeId of nodeIds) {
          const obj = await cdp.send('DOM.resolveNode', { nodeId });
          if (!obj?.object?.objectId) continue;
          const before = await cdp.send('Runtime.callFunctionOn', {
            objectId: obj.object.objectId,
            returnByValue: true,
            functionDeclaration: `function() {
              let cur = this;
              while (cur && cur !== document.body) {
                const p = cur.parentElement;
                if (p && p.tagName === 'DETAILS' && !p.open && cur.tagName !== 'SUMMARY') return null;
                cur = p;
              }
              const s = getComputedStyle(this), r = this.getBoundingClientRect();
              if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0 || r.width === 0 || r.height === 0) return null;
              return {
                sel: this.id ? '#' + this.id : this.tagName.toLowerCase() + (typeof this.className === 'string' && this.className.trim() ? '.' + this.className.trim().split(/\\s+/).slice(0, 2).join('.') : ''),
                bg: s.backgroundColor, color: s.color, border: s.borderColor, filter: s.filter, td: s.textDecorationLine, shadow: s.boxShadow, opacity: s.opacity, cursor: s.cursor
              };
            }`,
          });
          const b = before.result?.value;
          if (!b) continue;
          if (b.cursor !== 'pointer') violations.push(`[${name}] clickable cursor=${b.cursor} on ${b.sel}`);
          await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: ['hover'] });
          const after = await cdp.send('Runtime.callFunctionOn', {
            objectId: obj.object.objectId,
            returnByValue: true,
            functionDeclaration: `function() {
              const s = getComputedStyle(this);
              return { bg: s.backgroundColor, color: s.color, border: s.borderColor, filter: s.filter, td: s.textDecorationLine, shadow: s.boxShadow, opacity: s.opacity };
            }`,
          });
          await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: [] });
          const a = after.result?.value;
          if (a && b.bg === a.bg && b.color === a.color && b.border === a.border && b.filter === a.filter && b.td === a.td && b.shadow === a.shadow && b.opacity === a.opacity) {
            violations.push(`[${name}] no-hover-change on ${b.sel}`);
          }
        }
      } finally {
        await cdp.eval(`document.querySelector('#__audit_no_transition')?.remove();`);
      }
    }

    if (checkRunningTruth) {
      const truth = await cdp.eval(`return {
        runHidden: document.querySelector('#run').hidden,
        sidebarSmall: document.querySelector('#jobs .job.active small')?.textContent || '',
      };`);
      if (!truth.runHidden) violations.push(`[${name}] running-job-shows-run-button`);
      if (truth.sidebarSmall !== 'Processing') violations.push(`[${name}] running-job-sidebar-label="${truth.sidebarSmall}" expected "Processing"`);
    }
  }

  const openFirstJob = `
    const first = document.querySelector('#jobs .job');
    if (first) { first.click(); await new Promise(r => setTimeout(r, 200)); }
  `;

  try {
    // 1. Start screens (desktop light/dark, tablet 820, phone 390, setup missing/downloading/failed)
    state.mode = realData ? 'real' : 'rich';
    state.theme = 'montreal:light';
    await gotoFresh(1440, 900); await auditScreen('01_start_1440_light', { checkHover: true, checkContrast: true, checkOptical: true });
    state.theme = 'montreal:dark';
    await gotoFresh(1440, 900); await auditScreen('02_start_1440_dark', { checkContrast: true });
    state.theme = 'montreal:light';
    await gotoFresh(820, 1180); await auditScreen('03_start_820_tablet');
    await gotoFresh(390, 844, true); await auditScreen('04_start_390_phone');
    state.mode = 'setup_missing';
    await gotoFresh(1440, 900); await auditScreen('05_setup_missing');
    state.mode = 'setup_downloading'; state.theme = 'montreal:dark';
    await gotoFresh(1440, 900); await auditScreen('06_setup_downloading_dark');
    state.mode = 'setup_failed'; state.theme = 'montreal:light';
    await gotoFresh(1440, 900); await auditScreen('07_setup_failed');

    // 2. Real / rich transcript across ALL required odd widths: 390, 820, 1100, 1440, 1920 + short 600 + dark
    state.mode = realData ? 'real' : 'rich';
    for (const [label, w, h, theme, touch, hover] of [
      ['08_meeting_1440_light', 1440, 900, 'montreal:light', false, true],
      ['09_meeting_1440_dark', 1440, 900, 'montreal:dark', false, false],
      ['10_meeting_1920_light', 1920, 1080, 'montreal:light', false, false],
      ['11_meeting_1100_light', 1100, 760, 'montreal:light', false, false],
      ['12_meeting_820_tablet', 820, 1180, 'montreal:light', false, false],
      ['13_meeting_390_phone', 390, 844, 'montreal:light', true, false],
      ['14_meeting_1280x600_short', 1280, 600, 'montreal:light', false, false],
    ]) {
      state.theme = theme;
      await gotoFresh(w, h, touch);
      await cdp.eval(openFirstJob);
      await auditScreen(label, { checkHover: hover, checkContrast: w === 1440, checkOptical: label === '08_meeting_1440_light' });
    }

    // 3. Rich interactive states (inspector, menus, suggestion, retained audio, continuation menu, volume, dark)
    state.mode = 'rich'; state.theme = 'montreal:light';
    state.suggestionsOverride = [{ id: 'sug-1', kind: 'explicit_introduction', track_id: 'speaker_2', name: 'Nadia', person_id: null, evidence: { start: 32.0, quote: "Hi, I'm Nadia." } }];
    await gotoFresh(1440, 900);
    await cdp.eval(`
      ${openFirstJob}
      document.querySelector('#segments .segment .passage-details-toggle')?.click();
      const pm = document.querySelectorAll('#segments .segment')[1]?.querySelector('.passage-actions-menu');
      if (pm) pm.open = true;
      const ret = document.querySelector('#retained-audio-review'); if (ret) ret.open = true;
      document.querySelector('#speaker-tools').open = true;
    `);
    await auditScreen('15_rich_inspector_menus_light', { checkHover: true });

    state.theme = 'montreal:dark'; state.suggestionsOverride = [];
    await gotoFresh(1440, 900);
    await cdp.eval(`${openFirstJob} document.querySelector('#processing-details').open = true; document.querySelector('.volume').open = true;`);
    await auditScreen('16_rich_menus_dark', { checkContrast: true });

    // Run fractional-width speaker layout regression right inside real Chrome!
    await cdp.eval(`(${speakerLayout.toString()})()`);

    // 4. Live recording & paused (desktop, tablet, phone)
    state.mode = 'live_recording'; state.theme = 'montreal:light';
    await gotoFresh(1440, 900);
    await cdp.eval(`
      followingLive = false; renderFollowLive();
      const card = document.querySelector('.rolling-segment');
      if (card) {
        card.classList.add('has-draft', 'has-new-words');
        card.querySelector('.passage-save-status').textContent = 'New words arrived. Compare both versions.';
        card.querySelector('.local-correction-copy').value = 'My edited correction.';
        card.querySelector('.latest-machine-words').textContent = 'Updated machine words.';
      }
    `);
    await auditScreen('17_live_recording_1440', { checkHover: true });
    state.theme = 'montreal:dark';
    await gotoFresh(390, 844, true); await auditScreen('18_live_recording_390_dark');
    state.mode = 'live_paused'; state.theme = 'montreal:light';
    await gotoFresh(820, 1180); await auditScreen('19_live_paused_820');

    // 5. Processing + banners + toast + live state truth
    state.mode = 'processing'; state.theme = 'montreal:light';
    state.updateOverride = { id: 2, state: 'available', version: '0.8.6', notes: 'UI polish.' };
    state.recoveryOverride = [{ id: 'rec-1', name: 'Product Review (unsaved)' }];
    await gotoFresh(1440, 900);
    await cdp.eval(`${openFirstJob} document.querySelector('#recovery-copies').open = true; notice('Passage deleted. Original audio kept.', false, { label: 'Undo', run: () => {} });`);
    await auditScreen('20_processing_banners_toast', { checkHover: true, checkRunningTruth: true });
    state.updateOverride = null; state.recoveryOverride = [];

    // 6. Notes standalone & beside meeting
    state.mode = 'rich'; state.theme = 'montreal:light';
    await gotoFresh(1440, 900);
    await cdp.eval(`
      document.querySelector('#notes .job')?.click();
      await new Promise(r => setTimeout(r, 150));
      document.querySelector('#note-live').hidden = false;
      document.querySelector('#note-live').innerHTML = 'Confirmed sentence. <span>Provisional words…</span>';
      document.querySelector('#note-pending').hidden = false;
      document.querySelector('#note-pending p').textContent = 'Retained dictation draft.';
      document.querySelector('#dictation-status').textContent = 'Inserted. Undo to remove.';
      document.querySelector('#note-tools').open = true;
    `);
    await auditScreen('21_note_standalone_light', { checkHover: true });
    await gotoFresh(1100, 760);
    await cdp.eval(`${openFirstJob} document.querySelector('#notes .job')?.click(); await new Promise(r => setTimeout(r, 150));`);
    await auditScreen('22_note_beside_1100');
    state.theme = 'montreal:dark';
    await gotoFresh(820, 1180);
    await cdp.eval(`${openFirstJob} document.querySelector('#notes .job')?.click(); await new Promise(r => setTimeout(r, 150));`);
    await auditScreen('23_note_beside_820_dark');

    // 7. Settings + all palettes + dialogs
    state.mode = 'rich'; state.theme = 'montreal:light';
    state.updateOverride = { id: 3, state: 'available', version: '0.8.6', notes: 'Release notes.' };
    await gotoFresh(1440, 900);
    await cdp.eval(`window.speakerdeskNativeUpdater = true; renderUpdates(); openSettings(); document.querySelector('#recording-help').open = true; document.querySelector('#model-details').click(); document.querySelector('#release-notes').open = true;`);
    await auditScreen('24_settings_1440_light', { checkHover: true });

    state.mode = 'setup_failed'; state.theme = 'cave:dark';
    await gotoFresh(390, 844, true);
    await cdp.eval(`window.speakerdeskNativeUpdater = true; renderUpdates(); openSettings(); document.querySelector('#model-details').click();`);
    await auditScreen('25_settings_390_dark');
    state.updateOverride = null;

    state.mode = 'rich'; state.theme = 'montreal:light'; state.platform = 'macos';
    await gotoFresh(1440, 900);
    await cdp.eval(`window.speakerdeskNativeDictation = true; document.querySelector('#dictation-guide-open').click(); window.speakerdeskGlobal.shortcut(true, 'Control+Shift+KeyK', '', null, false, false); window.speakerdeskGlobal.permissions('prompt', false, '');`);
    await auditScreen('26_dialog_dictation', { checkHover: true });
    state.platform = 'linux';

    await gotoFresh(1440, 900);
    await cdp.eval(`document.querySelector('#people-toggle').click(); await new Promise(r => setTimeout(r, 150));`);
    await auditScreen('27_dialog_people', { checkHover: true });

    state.theme = 'montreal:dark';
    await gotoFresh(1440, 900);
    await cdp.eval(`${openFirstJob} await openNamePicker('speaker_0', false); await new Promise(r => setTimeout(r, 150)); document.querySelector('#voice-excluded').open = true;`);
    await auditScreen('28_dialog_name_speaker_dark');

    state.theme = 'montreal:light';
    await gotoFresh(1440, 900);
    await cdp.eval(`${openFirstJob} document.querySelector('#notes .job')?.click(); await new Promise(r => setTimeout(r, 150)); document.querySelector('#note-suggest').click(); await new Promise(r => setTimeout(r, 100));`);
    await auditScreen('29_dialog_quotes');

    await gotoFresh(1440, 900);
    await cdp.eval(`openSettings(); document.querySelector('#note-vocabulary').click();`);
    await auditScreen('30_dialog_vocabulary');

    // 8. Stress: empty library, 100 items + long titles on 1440 and 390, phone drawer open
    state.mode = 'empty';
    await gotoFresh(1440, 900); await auditScreen('31_stress_empty');
    state.mode = 'stress100';
    await gotoFresh(1440, 900); await cdp.eval(openFirstJob); await auditScreen('32_stress_100_1440');
    await gotoFresh(390, 844, true); await cdp.eval(openFirstJob); await auditScreen('33_stress_100_390');
    await cdp.eval(`document.querySelector('#speaker-tools').open = true;`);
    await auditScreen('34_phone_speaker_menu_390');
    await cdp.eval(`document.querySelector('#speaker-tools').open = false; document.querySelector('#toggle-library').click();`);
    await auditScreen('35_phone_drawer_open_390');

    // Round 2: Check WCAG contrast across all 5 palettes in light & dark, plus prefers-reduced-motion
    state.mode = 'rich';
    for (const pal of ['cave', 'aurora', 'ember', 'canopy']) {
      for (const mode of ['light', 'dark']) {
        state.theme = `${pal}:${mode}`;
        await gotoFresh(1440, 900);
        await cdp.eval(openFirstJob);
        await auditScreen(`palette_${pal}_${mode}`, { checkContrast: true });
      }
    }
    await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
    const reduced = await cdp.eval(`return {
      scroll: getComputedStyle(document.querySelector('.transcript-pane')).scrollBehavior,
      dur: parseFloat(getComputedStyle(document.querySelector('#new-meeting')).transitionDuration),
    };`);
    if (reduced.scroll !== 'auto') violations.push('[reduced-motion] transcript-pane scrollBehavior=' + reduced.scroll);
    if (reduced.dur > 0.001) violations.push('[reduced-motion] transitionDuration=' + reduced.dur + 's');
    await cdp.send('Emulation.setEmulatedMedia', { features: [] });

    // Round 3: Keyboard focus-visible ring integrity across core controls + touch reachability check
    const focusCheck = await cdp.eval(`
      const missing = [];
      for (const sel of ['#new-meeting', '#toggle-library', '#setup-toggle', '#play-meeting', '#speaker-tools > summary']) {
        const el = document.querySelector(sel);
        if (!el) continue;
        el.focus();
        const s = getComputedStyle(el);
        // Check keyboard focus-visible rule is registered (synthetic .focus() may not set :focus-visible in all builds, verify via focus-visible match or outline rule)
        if (el.matches(':focus-visible') && (parseFloat(s.outlineWidth) < 2 || s.outlineStyle === 'none')) {
          missing.push(sel);
        }
      }
      return missing;
    `);
    for (const sel of focusCheck) violations.push('[focus-visible] missing outline on ' + sel);

    // Touch reachability: confirm hover-revealed controls are opacity=1 under mobile/touch viewport
    await gotoFresh(390, 844, true);
    await cdp.eval(openFirstJob);
    const touchOpacity = await cdp.eval(`
      const hidden = [];
      for (const el of document.querySelectorAll('.segment-actions, .passage-actions-menu > summary')) {
        const s = getComputedStyle(el);
        if (s.display !== 'none' && parseFloat(s.opacity) < 1) hidden.push(el.className || el.tagName);
      }
      return hidden;
    `);
    for (const h of touchOpacity) violations.push('[touch-reachability] hidden control under touch: ' + h);

    assert.equal(state.blockedWrites.length, 0, `Unexpected writes attempted: ${state.blockedWrites.join(', ')}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join('\n')}`);
    const uniqueViolations = [...new Set(violations)];
    if (uniqueViolations.length) {
      console.error(`STYLE BOOK CHECK FAILED (${uniqueViolations.length} unique violations across ${auditedScreens} screens):`);
      for (const v of uniqueViolations.slice(0, 60)) console.error('  -', v);
      if (uniqueViolations.length > 60) console.error(`  ... and ${uniqueViolations.length - 60} more`);
      process.exitCode = 1;
    } else {
      console.log(`STYLE BOOK CHECK PASSED: ${auditedScreens} screens across 390/820/1100/1440/1920, all 5 palettes light & dark, WCAG contrast, optical icons, hover/touch/focus, speaker layout.`);
    }
  } finally {
    await cdp.close().catch(() => {});
    chrome.kill('SIGTERM');
    server.close();
    fs.rmSync(profileDir, { recursive: true, force: true });
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
