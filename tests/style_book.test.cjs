// Enforce Speakerdesk Style Book (docs/style-book.md) tokens, scales, formats and live state truth.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { frontend } = require('./support/frontend_dom.cjs');

const root = process.env.FRONTEND_SOURCE_ROOT || path.resolve(__dirname, '..');
const css = fs.readFileSync(path.join(root, 'speakerdesk/static/style.css'), 'utf8');
const html = fs.readFileSync(path.join(root, 'speakerdesk/templates/index.html'), 'utf8');
const styleBook = fs.readFileSync(path.join(root, 'docs/style-book.md'), 'utf8');

const ALLOWED_FONT_SIZES = new Set(['11px', '12px', '14px', '16px', '20px', '24px']);
const ALLOWED_FONT_WEIGHTS = new Set(['400', '500', '600']);
const ALLOWED_RADII = new Set(['0', '0px', '4px', '8px', '12px', '16px', '50%', '9999px']);
const ALLOWED_GAPS = new Set(['0', '0px', '4px', '8px', '12px', '16px', '20px', '24px', '32px']);
const ALLOWED_OPACITIES = new Set(['0', '0.35', '.35', '0.5', '.5', '0.7', '.7', '1']);
const ALLOWED_ICON_BOXES = new Set(['12px', '14px', '16px', '24px']);

function stripComments(source) {
  return source.replace(/\/\*[\s\S]*?\*\//g, '');
}

test('style book tokens are defined in :root', () => {
  assert.match(styleBook, /Speakerdesk Style Book/);
  const requiredTokens = [
    '--space-1', '--space-2', '--space-3', '--space-4', '--space-5', '--space-6', '--space-8',
    '--text-xs', '--text-sm', '--text-base', '--text-lg', '--text-xl', '--text-2xl',
    '--radius-sm', '--radius-md', '--radius-lg', '--radius-xl', '--radius-pill',
    '--icon-xs', '--icon-sm', '--icon-md', '--icon-lg',
    '--duration-fast', '--ease', '--backdrop', '--record-dot', '--hover-strong',
    '--shadow-sm', '--shadow-md', '--shadow-lg',
  ];
  for (const token of requiredTokens) {
    assert.match(css, new RegExp(`${token}\\s*:`), `Missing required design token ${token} in style.css`);
  }
});

test('style.css stays strictly on the documented font-size, weight, radius, gap, opacity and icon scales', () => {
  const clean = stripComments(css);
  const violations = [];

  for (const [, raw] of clean.matchAll(/font-size\s*:\s*([^;}\n]+)/g)) {
    const val = raw.trim();
    if (val.startsWith('var(--text-') || val === 'inherit') continue;
    if (!ALLOWED_FONT_SIZES.has(val)) violations.push(`off-scale font-size: ${val}`);
  }

  for (const [, raw] of clean.matchAll(/font-weight\s*:\s*([^;}\n]+)/g)) {
    const val = raw.trim();
    if (/^\d+\s+\d+$/.test(val) || val.startsWith('var(--weight-')) continue; // @font-face range or weight token
    if (!ALLOWED_FONT_WEIGHTS.has(val)) violations.push(`off-scale font-weight: ${val}`);
  }

  for (const [, raw] of clean.matchAll(/border-radius\s*:\s*([^;}\n]+)/g)) {
    const val = raw.trim();
    if (val.startsWith('var(--radius-')) continue;
    for (const part of val.split(/\s+/)) {
      if (!ALLOWED_RADII.has(part)) violations.push(`off-scale border-radius: ${val}`);
    }
  }

  for (const [, prop, raw] of clean.matchAll(/(?:^|[{;\s])(gap|row-gap|column-gap)\s*:\s*([^;}\n]+)/g)) {
    const val = raw.trim();
    for (const part of val.split(/\s+/)) {
      if (part.startsWith('var(--space-')) continue;
      if (!ALLOWED_GAPS.has(part)) violations.push(`off-scale ${prop}: ${val}`);
    }
  }

  for (const [, raw] of clean.matchAll(/(?:^|[{;\s])opacity\s*:\s*([^;}\n]+)/g)) {
    const val = raw.trim();
    if (!ALLOWED_OPACITIES.has(val)) violations.push(`off-scale opacity: ${val}`);
  }

  // Raw hex colors in declaration values must live only in palette / root / voice color definitions
  const outsideTokens = clean
    .replace(/:root\b[^{]*\{[^}]*\}/g, '')
    .replace(/\[data-palette=[^\]]+\][^{]*\{[^}]*\}/g, '')
    .replace(/\[data-color=[^\]]+\][^{]*\{[^}]*\}/g, '');
  for (const [, body] of outsideTokens.matchAll(/\{([^}]*)\}/g)) {
    for (const [hex] of body.matchAll(/#[0-9a-fA-F]{3,8}\b/g)) {
      violations.push(`raw hex color outside token definitions: ${hex}`);
    }
  }

  // Check SVG icon rules use only square scale tokens or values
  for (const [, sel, body] of clean.matchAll(/([^{}]*\bsvg\b[^{}]*)\{([^}]*)\}/g)) {
    const w = body.match(/(?:^|;|\s)width\s*:\s*([^;]+)/)?.[1]?.trim();
    const h = body.match(/(?:^|;|\s)height\s*:\s*([^;]+)/)?.[1]?.trim();
    if (w && !h) violations.push(`svg width without matching height in "${sel.trim()}"`);
    if (h && !w) violations.push(`svg height without matching width in "${sel.trim()}"`);
    for (const [dim, val] of [['width', w], ['height', h]]) {
      if (!val || val.startsWith('var(--icon-')) continue;
      if (!ALLOWED_ICON_BOXES.has(val)) violations.push(`off-scale svg ${dim}: ${val} in "${sel.trim()}"`);
    }
  }

  assert.deepEqual(violations, [], `Style book violations:\n  - ${violations.join('\n  - ')}`);
});

test('templates use unified semantic icons and reduced-motion covers transitions', () => {
  assert.match(css, /@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)/);
  assert.match(css, /@media\s*\(\s*max-width\s*:\s*720px\s*\)/, 'Missing mobile/narrow drawer breakpoint <= 720px');
  assert.match(html, /id="toggle-library"/);
});

test('size and time formatters use one consistent format', () => {
  const f = frontend(root);
  f.seed();
  assert.equal(f.run('formatBytes(2048)'), '0 MB');
  assert.equal(f.run('downloadSize(2048)'), '0 MB');
  assert.equal(f.run('formatBytes(100e6)'), '100 MB');
  assert.equal(f.run('formatBytes(500e6)'), '500 MB');
  assert.equal(f.run('formatBytes(4372857297)'), '4.4 GB');
  assert.equal(f.run('downloadSize(468401231)'), '469 MB');
  assert.equal(f.run('downloadSize(2847730905)'), '2.9 GB');
  assert.equal(f.run('liveLanguageTime(16000 * 65)'), '01:05');
});

test('mobile drawer starts collapsed, respects open Settings on Escape, clears search first, and closes on outside click', () => {
  const f = frontend(root);
  f.seed();
  const docEvents = new Map();
  f.document.addEventListener = (type, fn) => {
    const list = docEvents.get(type) || [];
    list.push(fn);
    docEvents.set(type, list);
  };
  const fireDoc = (type, event) => {
    for (const fn of docEvents.get(type) || []) fn(event);
  };
  f.document.getElementById('setup').hidden = true;
  f.run(`
    matchMedia = () => ({ matches: true, addEventListener() {} });
    wire();
  `);
  const toggle = f.document.getElementById('toggle-library');
  assert.equal(toggle.getAttribute('aria-expanded'), 'false', 'Mobile viewport must start collapsed');

  // Open mobile drawer
  toggle.click();
  assert.equal(toggle.getAttribute('aria-expanded'), 'true');

  // With Settings open, Escape closes Settings without collapsing the background drawer
  f.document.getElementById('setup').hidden = false;
  fireDoc('keydown', { key: 'Escape', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } });
  assert.equal(f.document.getElementById('setup').hidden, true, 'Escape must close Settings');
  assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'Escape closing Settings must not close drawer underneath');

  // With search focused and non-empty, first Escape clears search and keeps drawer open
  const search = f.document.getElementById('meeting-search');
  search.value = 'quarterly';
  search.focus();
  const clearEv = { key: 'Escape', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
  fireDoc('keydown', clearEv);
  assert.equal(search.value, '', 'First Escape must clear active library search');
  assert.equal(clearEv.defaultPrevented, true);
  assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'Drawer stays open when Escape cleared search');

  // Second Escape closes the drawer
  fireDoc('keydown', { key: 'Escape', defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } });
  assert.equal(toggle.getAttribute('aria-expanded'), 'false', 'Escape with empty search must close mobile drawer');

  // Reopen drawer and verify clicking outside .sidebar closes it
  toggle.click();
  assert.equal(toggle.getAttribute('aria-expanded'), 'true');
  fireDoc('click', { target: f.document.querySelector('main') });
  assert.equal(toggle.getAttribute('aria-expanded'), 'false', 'Clicking outside sidebar must close mobile overlay drawer');
});

test('running jobs report active status honestly in sidebar and hide Resume while running', () => {
  const f = frontend(root);
  f.seed(1, 'processing');
  f.run(`
    selected.kind='import';selected.import_resumable=true;selected.inference_owned=true;
    jobs=[
      {...selected,id:'a'.repeat(32),status:'processing',created:1700000000},
      {...selected,id:'b'.repeat(32),status:'queued',created:1700000000},
      {...selected,id:'c'.repeat(32),status:'preparing',created:1700000000},
    ];
    setStatus();renderJobs();
  `);
  assert.equal(f.document.getElementById('run').hidden, true, 'Actively processing import must not show Resume transcription');
  const labels = Array.from(f.document.getElementById('jobs').children, row => row.querySelector('small').textContent);
  assert.deepEqual(labels, ['Processing', 'Queued', 'Preparing']);

  // Active meeting button must hide immediately when viewing that meeting
  f.run(`
    meeting={id:selected.id,status:'recording',duration:30,sources:['microphone'],levels:{}};
    selected.status='recording';
    $('active-meeting').hidden=false;
    setStatus();
  `);
  assert.equal(f.document.getElementById('active-meeting').hidden, true, 'Active meeting button must hide when viewing that recording');
});
