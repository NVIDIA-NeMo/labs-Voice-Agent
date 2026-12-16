// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// PaperDesk sample portal: countdown, draft persistence, submit dialog. No network calls.
(function () {
  const WINDOW_MS = 18 * 60 * 1000; // "Rebuttal closes in 18:00" at the start of the story
  const store = window.sessionStorage;
  const page = document.body.dataset.page;

  // Opening "My submissions" starts the story again: new deadline, empty drafts.
  if (page === 'index') {
    Object.keys(store).filter((k) => k.startsWith('pd.')).forEach((k) => store.removeItem(k));
  }
  let deadline = Number(store.getItem('pd.deadline'));
  if (!deadline) {
    deadline = Date.now() + WINDOW_MS;
    store.setItem('pd.deadline', String(deadline));
  }

  const pad = (n) => String(n).padStart(2, '0');
  const remainingMs = () => Math.max(0, deadline - Date.now());
  // The story clock: the deadline is midnight, so "now" is midnight minus what is left.
  const storyTime = () => {
    const minutesLeft = Math.ceil(remainingMs() / 60000);
    const total = 24 * 60 - minutesLeft;
    const h = Math.floor(total / 60) % 24;
    const m = total % 60;
    return `${((h + 11) % 12) + 1}:${pad(m)} ${h >= 12 ? 'pm' : 'am'}`;
  };

  const clock = document.getElementById('countdown');
  const tick = () => {
    if (!clock) return;
    if (store.getItem('pd.submitted')) {
      clock.textContent = 'received';
      clock.parentElement.classList.add('closed');
      clock.parentElement.firstElementChild.textContent = 'Rebuttal';
      return;
    }
    const s = Math.ceil(remainingMs() / 1000);
    clock.textContent = `${pad(Math.floor(s / 60))}:${pad(s % 60)}`;
  };
  tick();
  setInterval(tick, 250);

  // ----- rebuttal boxes -----
  const boxes = Array.from(document.querySelectorAll('textarea[data-rebuttal]'));
  const refresh = (box) => {
    const counter = document.getElementById(`count-${box.dataset.rebuttal}`);
    if (counter) counter.textContent = `${box.value.length} / ${box.maxLength}`;
    box.style.height = 'auto';
    box.style.height = `${box.scrollHeight + 2}px`;
  };
  boxes.forEach((box) => {
    const key = `pd.draft.${box.dataset.rebuttal}`;
    box.value = store.getItem(key) || '';
    refresh(box);
    box.addEventListener('input', () => {
      store.setItem(key, box.value);
      refresh(box);
    });
  });
  window.addEventListener('resize', () => boxes.forEach(refresh));

  // ----- submit -----
  const submit = document.getElementById('submit-rebuttal');
  const modal = document.getElementById('received-modal');
  const lock = (when) => {
    boxes.forEach((box) => (box.readOnly = true));
    if (submit) {
      submit.disabled = true;
      submit.textContent = 'Rebuttal submitted';
    }
    const note = document.getElementById('submit-note');
    if (note) note.textContent = `Rebuttal received at ${when}. Thank you.`;
  };
  if (submit) {
    const already = store.getItem('pd.submitted');
    if (already) lock(already);
    submit.addEventListener('click', () => {
      const when = storyTime();
      store.setItem('pd.submitted', when);
      lock(when);
      tick();
      document.getElementById('received-time').textContent = when;
      modal.classList.add('open');
    });
    modal.addEventListener('click', () => modal.classList.remove('open'));
  }
})();
