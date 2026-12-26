// Opt in with an installed Playwright engine and an offline-built inference-fixture.
// SPEAKERDESK_LAYOUT_BROWSER=chromium node --test tests/*.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');

const engine = process.env.SPEAKERDESK_LAYOUT_BROWSER;
test('synthetic speaker layout, repair and persistence in a browser', {
  skip: engine ? false : 'Set SPEAKERDESK_LAYOUT_BROWSER with local fixtures and Playwright available',
}, () => {
  assert(['chromium', 'webkit', 'firefox'].includes(engine), 'Unknown Playwright engine');
  execFileSync(process.execPath, ['tests/speaker_repair_browser.cjs', engine], {
    cwd: path.resolve(__dirname, '..'),
    stdio: 'inherit',
  });
});
