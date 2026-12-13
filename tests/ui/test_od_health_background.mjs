/**
 * The Health page's daemon card says when the background worker is in trouble (4.2.37, plan 2.1:
 * "surfaced in slm doctor and the dashboard, never silent"). A healthy worker adds nothing.
 */
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { JSDOM } from 'jsdom';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '../../src/superlocalmemory/ui/js/od-health.js'), 'utf8');
const flush = () => new Promise((r) => setTimeout(r, 30));

async function daemonCard(background) {
  const d = new JSDOM('<!DOCTYPE html><html><body><div id="health"></div></body></html>',
                      { runScripts: 'outside-only', url: 'http://localhost:8765/' });
  const answers = {
    '/health': { status: 'ok', runtime_state: 'serving_full', version: '4.2.37' },
    '/api/background/status': background && { success: true, background },
  };
  d.window.fetch = (url) => Promise.resolve(
    { ok: Boolean(answers[url]), json: () => Promise.resolve(answers[url]) });
  d.window.eval(SRC);
  d.window.odRenderHealth(d.window.document.getElementById('health'));
  await flush();
  return d.window.document.querySelector('#od-h-status .card').textContent;
}

describe('background worker on the daemon card', () => {
  it('says so when the worker keeps crashing', async () => {
    const text = await daemonCard({ host: 'process', state: 'broken' });
    assert.match(text, /Degraded/);
    assert.match(text, /background worker: broken/);
  });

  it('stays quiet when the worker is fine or cannot be asked', async () => {
    for (const background of [{ host: 'process', state: 'ready' }, { host: 'thread', state: 'disabled' }, null]) {
      const text = await daemonCard(background);
      assert.match(text, /Healthy/);
      assert.doesNotMatch(text, /background worker/);
    }
  });
});
