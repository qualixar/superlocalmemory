/**
 * tests/ui/test_lessons_pane.mjs — the Lessons pane (4.2.46).
 * A person sees what each lesson does, accepts what an agent proposed, and can
 * switch lessons off. Everything from the API is text, never HTML.
 */
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { buildHarness, evalModule, flushPromises } from './harness.mjs';

const EVIL = '<img src=x onerror="window.__pwned=1">';
const lesson = (over) => ({ lesson_id: 'a'.repeat(20), state: 'active', action: 'start_agent', advice: 'Name a model.',
    because: 'always name a model', project: '', when: [{ op: 'missing', field: 'model' }], unless: [],
    spoke: 0, changed: 0, went_ahead: 0, needs_review: false, ...over });

async function show(lessons, mode = 'on') {
    const h = buildHarness(['root'], { ok: true, status: 200, json: {} });
    const calls = [];
    h.window.fetch = (url, init) => {
        calls.push([(init && init.method) || 'GET', url, init && init.body ? JSON.parse(init.body) : null]);
        return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ lessons, mode }) });
    };
    evalModule(h, 'od-lessons.js');
    const root = h.document.getElementById('root');
    root.innerHTML = h.window.ODLessons.pane('m');
    h.window.ODLessons.onShow('m');
    await flushPromises();
    const press = async (sel) => { root.querySelector(sel).click(); await flushPromises(); };
    return { h, root, calls, press };
}

describe('Lessons pane', () => {
    it('explains itself when there are none', async () => {
        const { root } = await show([]);
        assert.match(root.textContent, /No lessons yet/);
        assert.match(root.textContent, /What you ask for in the moment always wins/);
    });

    it('shows a proposal first, says it does nothing yet, and accepts it', async () => {
        const { root, calls, press } = await show([lesson({}), lesson({ lesson_id: 'b'.repeat(20), state: 'suggested', advice: 'Second.' })]);
        const rows = root.querySelectorAll('[data-lesson-row]');
        assert.match(rows[0].textContent, /Second\..*Waits for your yes/s);
        await press('[data-lessons-act="active"]');
        assert.deepEqual(calls[1], ['PATCH', '/api/v3/lessons/' + 'b'.repeat(20), { state: 'active' }]);
    });

    it('says what a lesson did and asks when agents keep going ahead', async () => {
        const { root, calls, press } = await show([lesson({ spoke: 4, changed: 1, went_ahead: 3, needs_review: true })]);
        assert.match(root.textContent, /Starting an agent, no model named/);
        assert.match(root.textContent, /Reminded 4 times · changed course 1 · went ahead 3/);
        assert.match(root.textContent, /Do you still want this\?/);
        await press('[data-lessons-act="delete"]');
        assert.equal(calls[1][0], 'DELETE');
    });

    it('switches the mode', async () => {
        const { root, calls, press } = await show([], 'on');
        assert.equal(root.querySelector('[aria-checked="true"]').textContent, 'On');
        await press('[data-mode="off"]');
        assert.deepEqual(calls[1], ['POST', '/api/v3/lessons/mode', { mode: 'off' }]);
    });

    it('renders markup from the API as text', async () => {
        const { h, root } = await show([lesson({ advice: EVIL, because: EVIL, project: EVIL, when: [{ op: 'has', field: 'command', words: [EVIL] }] })]);
        assert.equal(root.querySelectorAll('img').length, 0);
        assert.equal(h.window.__pwned, undefined);
    });
});
