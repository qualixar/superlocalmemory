// od-lessons.js — the Lessons pane of the Memories page (4.2.46)
// Public: window.ODLessons = { pane(id), onShow(id) }
// CSP-safe: own event delegation on the pane. XSS-safe: every API value is set
// with textContent, never as HTML.
//
// A lesson is something a person taught their agents about one action. Here they
// see each one with what it did, accept or remove what an agent proposed, and
// choose whether lessons speak at all.
//
// Endpoints: GET /api/v3/lessons        PATCH|DELETE /api/v3/lessons/{id}
//            POST /api/v3/lessons/mode
(function () {
  'use strict';

  var _MODES = [['on', 'On', 'Your agent gets one second look before it repeats something you corrected.'],
                ['suggest', 'Learn only', 'Lessons are saved and counted, but never speak.'],
                ['off', 'Off', 'Lessons do nothing. The ones you have are kept.']];
  var _ACTIONS = { start_agent: 'Starting an agent', run_command: 'Running a command', edit_file: 'Editing a file',
                   read_file: 'Reading a file', web: 'Using the web', send_message: 'Sending a message' };

  function _el(tag, attrs, text) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'style') e.style.cssText = attrs[k];
      else e.setAttribute(k, attrs[k]);
    });
    if (text != null) e.textContent = String(text);
    return e;
  }

  function pane(id) {
    return (
      '<div id="' + id + '-lessons" style="padding-top:12px">' +
        '<p style="font-size:13px;color:var(--fg-2);margin-bottom:12px">' +
          'When you correct an agent about something it does, it can save a lesson. The next time any of ' +
          'your agents is about to do the same thing, it is reminded once and can change course. ' +
          'What you ask for in the moment always wins.' +
        '</p>' +
        '<div id="' + id + '-lessons-mode" role="radiogroup" aria-label="Lessons" style="margin-bottom:14px"></div>' +
        '<div id="' + id + '-lessons-msg" role="status" style="font-size:12px;margin:8px 0;color:var(--fg-2)"></div>' +
        '<div id="' + id + '-lessons-list">Loading your lessons…</div>' +
      '</div>'
    );
  }

  function onShow(id) {
    var root = document.getElementById(id + '-lessons');
    if (!root) return;
    if (root.dataset.wired !== '1') {
      root.dataset.wired = '1';
      root.addEventListener('click', function (ev) { _click(id, ev); });
    }
    _refresh(id);
  }

  function _api(method, url, body) {
    var init = { method: method };
    if (body) { init.headers = { 'Content-Type': 'application/json' }; init.body = JSON.stringify(body); }
    return fetch(url, init).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (r.ok) return d;
        throw new Error(typeof d.detail === 'string' ? d.detail : 'The request failed (HTTP ' + r.status + ').');
      });
    });
  }

  function _say(id, text, bad) {
    var msg = document.getElementById(id + '-lessons-msg');
    if (!msg) return;
    msg.textContent = text || '';
    msg.style.color = bad ? 'var(--danger, #c0392b)' : 'var(--fg-2)';
  }

  function _refresh(id) {
    return _api('GET', '/api/v3/lessons').then(function (d) {
      _renderMode(id, d.mode);
      _renderList(id, d.lessons || []);
    }).catch(function (e) {
      var list = document.getElementById(id + '-lessons-list');
      if (list) list.textContent = 'Could not load your lessons: ' + e.message;
    });
  }

  function _renderMode(id, mode) {
    var box = document.getElementById(id + '-lessons-mode');
    if (!box) return;
    box.textContent = '';
    _MODES.forEach(function (m) {
      box.appendChild(_el('button', { 'data-lessons-act': 'mode', 'data-mode': m[0], role: 'radio',
        'aria-checked': String(m[0] === mode), 'class': 'btn sm' + (m[0] === mode ? ' primary' : ''),
        style: 'margin-right:6px' }, m[1]));
      if (m[0] === mode) box.dataset.says = m[2];
    });
    box.appendChild(_el('span', { style: 'font-size:12px;color:var(--fg-3);margin-left:6px' }, box.dataset.says || ''));
  }

  function _when(l) {
    var bits = (l.when || []).map(function (c) {
      var words = (c.words || []).join(' or ');
      if (c.op === 'missing') return 'no ' + c.field + ' named';
      if (c.op === 'count') return c.n + ' within ' + c.minutes + ' minutes';
      if (c.op === 'path') return 'file ' + words;
      return c.field + (c.op === 'has' ? ' has ' : ' has none of ') + words;
    });
    var start = _ACTIONS[l.action] || l.action.replace('tool:', 'Using ');
    return start + (bits.length ? ', ' + bits.join(' and ') : '') + (l.project ? ' · in ' + l.project : '');
  }

  function _did(l) {
    if (l.state === 'suggested') return 'Waits for your yes. It does nothing until then.';
    if (!l.spoke) return 'Has not come up yet.';
    return 'Reminded ' + l.spoke + (l.spoke === 1 ? ' time' : ' times') + ' · changed course ' + l.changed +
      ' · went ahead ' + l.went_ahead;
  }

  function _row(l) {
    var row = _el('div', { 'data-lesson-row': l.lesson_id, style: 'display:flex;gap:10px;align-items:flex-start;' +
      'padding:11px 0;border-bottom:1px solid var(--border)' + (l.state === 'paused' ? ';opacity:.65' : '') });
    var text = _el('div', { style: 'flex:1;min-width:0' });
    text.appendChild(_el('div', { style: 'font-weight:600;color:var(--fg)' }, l.advice));
    text.appendChild(_el('div', { style: 'font-size:12px;color:var(--fg-3)' }, _when(l)));
    if (l.because) text.appendChild(_el('div', { style: 'font-size:12px;color:var(--fg-2)' }, 'You said: “' + l.because + '”'));
    text.appendChild(_el('div', { style: 'font-size:12px;color:var(--fg-3)' }, _did(l)));
    if (l.needs_review) {
      text.appendChild(_el('div', { style: 'font-size:12px;color:var(--fg);font-weight:600' },
        'Agents went ahead the last few times. Do you still want this?'));
    }
    row.appendChild(text);
    var acts = l.state === 'active' ? [['paused', 'Pause', 'btn sm']] :
      [['active', l.state === 'suggested' ? 'Accept' : 'Turn on', 'btn sm primary']];
    if (l.needs_review) acts.unshift(['active', 'Keep it', 'btn sm primary']);
    acts.concat([['delete', 'Delete', 'btn sm']]).forEach(function (a) {
      row.appendChild(_el('button', { 'data-lessons-act': a[0], 'data-id': l.lesson_id, 'class': a[2] }, a[1]));
    });
    return row;
  }

  function _renderList(id, lessons) {
    var list = document.getElementById(id + '-lessons-list');
    if (!list) return;
    list.textContent = '';
    if (!lessons.length) {
      var empty = _el('div', { 'class': 'slm-empty', 'data-lessons-empty': '1' });
      var body = _el('div', { 'class': 'slm-empty-body' });
      body.appendChild(_el('h4', { 'class': 'slm-empty-title' }, 'No lessons yet'));
      body.appendChild(_el('p', null, 'Correct your agent in plain words, for example “never edit files in dist, ' +
        'change the source instead”. It can save that as a lesson, and it will show here.'));
      empty.appendChild(body);
      list.appendChild(empty);
      return;
    }
    var order = { suggested: 0, active: 1, paused: 2, retired: 3 };
    lessons.slice().sort(function (a, b) {
      return (b.needs_review - a.needs_review) || (order[a.state] - order[b.state]);
    }).forEach(function (l) { list.appendChild(_row(l)); });
  }

  function _click(id, ev) {
    var b = ev.target.closest ? ev.target.closest('[data-lessons-act]') : null;
    if (!b) return;
    var act = b.dataset.lessonsAct;
    var url = '/api/v3/lessons/' + (act === 'mode' ? 'mode' : encodeURIComponent(b.dataset.id));
    var go = act === 'mode' ? _api('POST', url, { mode: b.dataset.mode }) :
      act === 'delete' ? _api('DELETE', url) : _api('PATCH', url, { state: act });
    _say(id, '');
    go.then(function () { return _refresh(id); }).catch(function (e) { _say(id, e.message, true); });
  }

  window.ODLessons = { pane: pane, onShow: onShow };
})();
