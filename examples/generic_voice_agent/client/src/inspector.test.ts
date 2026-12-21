/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Regression tests for the pipeline inspector. Run with `npm test`.
 */
// @vitest-environment jsdom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { Inspector, MAX_TURNS, parseSegments, setConnected } from './inspector';

const style = document.createElement('style');
style.textContent = readFileSync(resolve(__dirname, 'style.css'), 'utf8');
document.head.append(style);
const frame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

function mount(): { inspector: Inspector; root: HTMLElement } {
  document.body.innerHTML = '<div id="inspector"></div>';
  const root = document.getElementById('inspector')!;
  const inspector = new Inspector(root);
  inspector.hello({ enabled: true, asr: 'asr', llm: 'llm', tts: 'tts', end_of_turn: 'smart_turn_v3', tools: [] });
  return { inspector, root };
}

/** One user turn with a tool call and an agent reply. Returns the server clock after it. */
function turn(inspector: Inspector, index: number, t: number): number {
  const event = (name: string, at: number, extra: Record<string, unknown> = {}) =>
    inspector.handle({ type: 'pipeline-event', event: name, t: at, ...extra });
  event('vad.start', t);
  inspector.userTranscript(`request ${index}`, true);
  event('vad.stop', t + 1);
  event('eot.decision', t + 1.1, { source: 'smart_turn_v3', vad_stop_to_decision_ms: 100 });
  event('tool.start', t + 1.2, { id: `call-${index}`, name: 'tool_search', arguments: { query: `q${index}` } });
  event('tool.end', t + 1.5, { id: `call-${index}`, name: 'tool_search', ms: 300, ok: true });
  inspector.agentStarted();
  event('bot.start', t + 1.6);
  inspector.agentTranscript(`reply ${index}`);
  event('bot.stop', t + 3);
  return t + 4;
}

describe('speaker tags', () => {
  it('splits a transcript at every tag', () => {
    expect(parseSegments('<speaker_0> Good morning, <speaker_1> Bob!')).toEqual([
      { speaker: '0', text: 'Good morning,' },
      { speaker: '1', text: 'Bob!' },
    ]);
    expect(parseSegments('no tags here')).toEqual([{ speaker: null, text: 'no tags here' }]);
    expect(parseSegments('<speaker_2> one <speaker_2> two')).toEqual([{ speaker: '2', text: 'one two' }]);
  });

  it('shows each speaker of a final transcript in one timeline turn', async () => {
    const { inspector, root } = mount();
    inspector.handle({ type: 'pipeline-event', event: 'vad.start', t: 10 });
    inspector.userTranscript('<speaker_0> Good morning, <speaker_1> Bob!', true);
    inspector.handle({ type: 'pipeline-event', event: 'eot.decision', t: 11, source: 'smart_turn_v3' });
    await frame();

    const lines = root.querySelectorAll('.insp-transcript .insp-user');
    expect(lines.length).toBe(1);
    const labels = Array.from(lines[0].querySelectorAll('.insp-who')).map((node) => node.textContent);
    expect(labels).toEqual(['Speaker 0', 'Speaker 1']);
    expect(lines[0].querySelector('.insp-text')!.textContent).toBe('Good morning, Speaker 1 Bob!');
    const inline = lines[0].querySelector('.insp-who-inline') as HTMLElement;
    expect(inline.dataset.speaker).toBe('1');

    const rows = root.querySelectorAll('.insp-timeline .insp-row');
    expect(rows.length).toBe(1);
    expect(rows[0].querySelector('.insp-who')!.textContent).toBe('Speakers 0, 1');
    expect(rows[0].querySelector('.insp-row-text')!.textContent).toBe('Good morning, Bob!');
  });

  it('keeps a single label for a single speaker', () => {
    const { inspector, root } = mount();
    inspector.userTranscript('<speaker_1> Hello there', true);
    const line = root.querySelector('.insp-transcript .insp-user')!;
    expect(Array.from(line.querySelectorAll('.insp-who')).map((node) => node.textContent)).toEqual(['Speaker 1']);
    expect(line.querySelector('.insp-text')!.textContent).toBe('Hello there');
  });
});

describe('history limit', () => {
  it('drops the transcript and tool entries of expired turns', async () => {
    const { inspector, root } = mount();
    inspector.agentTranscript('greeting'); // shown before the first turn
    let t = 100;
    for (let index = 0; index < MAX_TURNS + 2; index++) t = turn(inspector, index, t);
    await frame();

    expect(root.querySelectorAll('.insp-timeline .insp-row').length).toBe(MAX_TURNS);
    expect(root.querySelectorAll('.insp-transcript .insp-user').length).toBe(MAX_TURNS);
    expect(root.querySelectorAll('.insp-transcript .insp-agent').length).toBe(MAX_TURNS);
    expect(root.querySelectorAll('.insp-toollog .insp-tool-line').length).toBe(MAX_TURNS);
    const text = root.querySelector('.insp-transcript')!.textContent!;
    expect(text).not.toContain('greeting');
    expect(text).not.toContain('request 1 ');
    expect(text).toContain(`reply ${MAX_TURNS + 1}`);
  });

  it('applies the limit to turns that start as an interruption', async () => {
    const { inspector, root } = mount();
    let t = 100;
    for (let index = 0; index < MAX_TURNS; index++) t = turn(inspector, index, t);
    // The user speaks over the agent: the speech is held back until it proves to be a turn.
    inspector.handle({ type: 'pipeline-event', event: 'bot.start', t });
    inspector.handle({ type: 'pipeline-event', event: 'vad.start', t: t + 0.5 });
    inspector.userTranscript('stop', false);
    inspector.handle({ type: 'pipeline-event', event: 'barge_in', t: t + 1 });
    inspector.handle({ type: 'pipeline-event', event: 'eot.decision', t: t + 1.5, source: 'smart_turn_v3' });
    await frame();

    expect(root.querySelectorAll('.insp-timeline .insp-row').length).toBe(MAX_TURNS);
    expect(root.querySelectorAll('.insp-transcript .insp-user').length).toBe(MAX_TURNS);
    expect(root.querySelector('.insp-transcript')!.textContent).not.toContain('reply 0');
    expect(root.querySelectorAll('.insp-toollog .insp-tool-line').length).toBe(MAX_TURNS - 1);
  });
});

describe('redrawing', () => {
  let frames = 0;
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    frames = 0;
    const original = window.requestAnimationFrame;
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      frames += 1;
      return original(callback);
    });
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('stops when the conversation is idle', () => {
    const { inspector } = mount();
    turn(inspector, 0, 100);
    vi.advanceTimersByTime(1000);
    frames = 0;
    vi.advanceTimersByTime(10000);
    expect(frames).toBe(0);
  });

  it('redraws a growing bar at a limited rate', () => {
    const { inspector, root } = mount();
    inspector.handle({ type: 'pipeline-event', event: 'vad.start', t: 100 });
    inspector.userTranscript('still talking', false);
    vi.advanceTimersByTime(200);
    const width = () => parseFloat((root.querySelector('.insp-bar-user') as HTMLElement).style.width);
    const before = width();
    frames = 0;
    vi.advanceTimersByTime(1000);
    expect(width()).toBeGreaterThan(before);
    expect(frames).toBeGreaterThan(5);
    expect(frames).toBeLessThan(20);
  });

  it('stops after speech over the agent that never became a turn', () => {
    const { inspector, root } = mount();
    turn(inspector, 0, 100);
    inspector.handle({ type: 'pipeline-event', event: 'bot.start', t: 110 });
    inspector.handle({ type: 'pipeline-event', event: 'vad.start', t: 111 }); // a cough, no words follow
    inspector.handle({ type: 'pipeline-event', event: 'vad.stop', t: 111.4 });
    inspector.handle({ type: 'pipeline-event', event: 'bot.stop', t: 112 });
    vi.advanceTimersByTime(8000);
    frames = 0;
    vi.advanceTimersByTime(10000);
    expect(frames).toBe(0);
    expect(root.querySelectorAll('.insp-timeline .insp-row').length).toBe(1);
  });
});

describe('interrupted sessions', () => {
  let frames = 0;
  const send = (inspector: Inspector, name: string, t: number, extra: Record<string, unknown> = {}) =>
    inspector.handle({ type: 'pipeline-event', event: name, t, ...extra });
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    const original = window.requestAnimationFrame;
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      frames += 1;
      return original(callback);
    });
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('gives an utterance that follows noise over the agent one finished row', () => {
    const { inspector, root } = mount();
    turn(inspector, 0, 100);
    send(inspector, 'bot.start', 110);
    send(inspector, 'vad.start', 111); // a cough over the agent, no words
    send(inspector, 'vad.stop', 111.4);
    send(inspector, 'bot.stop', 112);
    send(inspector, 'vad.start', 113); // the real utterance, less than four seconds later
    inspector.userTranscript('a real request', false);
    send(inspector, 'vad.stop', 114);
    inspector.userTranscript('a real request', true);
    send(inspector, 'eot.decision', 114.1, { source: 'smart_turn_v3', vad_stop_to_decision_ms: 100 });
    send(inspector, 'bot.start', 114.6);
    send(inspector, 'bot.stop', 116);
    vi.advanceTimersByTime(8000);

    const rows = root.querySelectorAll('.insp-timeline .insp-row');
    expect(rows.length).toBe(2);
    expect(rows[1].querySelectorAll('.insp-bar-user').length).toBe(2); // the cough and the utterance
    expect(root.querySelector('.insp-timeline')!.textContent).not.toContain('listening');
    expect(root.querySelectorAll('.insp-transcript .insp-user').length).toBe(2);
    frames = 0;
    vi.advanceTimersByTime(10000);
    expect(frames).toBe(0);
  });

  it('ends the bars of a connection that dropped', () => {
    const { inspector, root } = mount();
    send(inspector, 'vad.start', 100);
    inspector.userTranscript('tell me a long story', true);
    send(inspector, 'vad.stop', 101);
    send(inspector, 'eot.decision', 101.1, { source: 'smart_turn_v3', vad_stop_to_decision_ms: 100 });
    send(inspector, 'tool.start', 101.2, { id: 'call-1', name: 'tool_search', arguments: {} });
    send(inspector, 'bot.start', 101.5);
    vi.advanceTimersByTime(500);

    inspector.disconnected();
    vi.advanceTimersByTime(200);
    const widths = () => Array.from(root.querySelectorAll('.insp-timeline .insp-row')[0].querySelectorAll('.insp-bar-tts, .insp-bar-tool'))
      .map((bar) => (bar as HTMLElement).style.width);
    const before = widths();
    expect(before.length).toBe(2);
    expect(root.querySelector('.insp-tool-line')!.classList.contains('insp-running')).toBe(false);
    expect(root.querySelectorAll('.insp-active').length).toBe(0);
    frames = 0;
    vi.advanceTimersByTime(10000);
    expect(frames).toBe(0);
    expect(widths()).toEqual(before);

    // The next session: its greeting and first turn do not touch the old row.
    send(inspector, 'bot.start', 130);
    send(inspector, 'bot.stop', 132);
    send(inspector, 'tool.end', 132.5, { id: 'call-1', name: 'tool_search', ms: 100, ok: true });
    turn(inspector, 1, 140);
    vi.advanceTimersByTime(1000);
    const rows = root.querySelectorAll('.insp-timeline .insp-row');
    expect(rows.length).toBe(2);
    expect(widths()).toEqual(before);
  });

  it('switches every stage chip off on reset', () => {
    const { inspector, root } = mount();
    turn(inspector, 0, 100);
    send(inspector, 'vad.start', 110);
    inspector.userTranscript('look it up', true);
    send(inspector, 'eot.decision', 111, { source: 'smart_turn_v3' });
    send(inspector, 'tool.start', 111.2, { id: 'call-x', name: 'tool_search', arguments: {} });
    expect(root.querySelector('.insp-chip.insp-tools')!.classList.contains('insp-active')).toBe(true);

    inspector.clear(); // no tool.end follows
    expect(root.querySelectorAll('.insp-active').length).toBe(0);
    send(inspector, 'bot.start', 120); // the new greeting
    send(inspector, 'bot.stop', 122);
    vi.advanceTimersByTime(1000);
    expect(root.querySelectorAll('.insp-active').length).toBe(0);
  });
});

describe('shared client layout', () => {
  beforeEach(() => {
    document.body.className = '';
    document.body.innerHTML = '<div class="server-selection"></div><div id="inspector"></div>';
  });

  it('shows the transcript immediately and only adds details when enabled', () => {
    const root = document.getElementById('inspector')!;
    const inspector = new Inspector(root);
    const visible = (selector: string) => getComputedStyle(root.querySelector(selector)!).display !== 'none';
    const panels = ['.insp-pipeline', '.insp-timeline-panel', '.insp-tools-panel'];
    expect(visible('.insp-transcript-panel')).toBe(true);
    expect(panels.some(visible)).toBe(false);
    inspector.agentTranscript('Welcome!');
    inspector.handle({ type: 'pipeline-event', event: 'tool.start', t: 1, name: 'tool_hidden', id: '1' });
    expect(root.querySelector('.insp-tool-line')).toBeNull();

    inspector.hello({ enabled: true, tools: ['tool_search'] });
    expect(panels.every(visible)).toBe(true);
    inspector.disconnected();
    inspector.beginSession();
    expect(panels.some(visible)).toBe(false);
    expect(visible('.insp-transcript-panel')).toBe(true);
    expect(root.querySelector('.insp-transcript')!.textContent).toContain('Welcome!');
  });

  it('separates turns and preserves speaker labels without pipeline events', () => {
    const root = document.getElementById('inspector')!;
    const inspector = new Inspector(root);
    inspector.userTranscript('preliminary', false);
    inspector.userTranscript('<speaker_1> hello <speaker_2> there', true);
    inspector.agentTranscript('Hi');
    inspector.agentTranscript('everyone');
    inspector.userTranscript('another question', true);
    const labels = Array.from(root.querySelectorAll('.insp-who'), label => label.textContent);
    const lines = Array.from(root.querySelectorAll('.insp-text'), line => line.textContent);
    expect(labels).toEqual(['Speaker 1', 'Speaker 2', 'Agent', 'User']);
    expect(lines).toEqual(['hello Speaker 2 there', 'Hi everyone', 'another question']);
    expect(root.querySelector('.insp-row')).toBeNull();
    inspector.clear();
    expect(root.querySelector('.insp-line')).toBeNull();
  });

  it('keeps a completed turn when pipeline-info arrives late', () => {
    const root = document.getElementById('inspector')!;
    const inspector = new Inspector(root);
    inspector.userTranscript('before', true);
    inspector.hello({ enabled: true });
    inspector.handle({ type: 'pipeline-event', event: 'vad.start', t: 1 });
    inspector.userTranscript('after', true);
    inspector.handle({ type: 'pipeline-event', event: 'eot.decision', t: 2 });
    expect(Array.from(root.querySelectorAll('.insp-text'), node => node.textContent)).toEqual(['before', 'after']);
  });

  it('bounds transcript history even when the server never answers pipeline-info', () => {
    const root = document.getElementById('inspector')!;
    const inspector = new Inspector(root);
    for (let i = 0; i <= MAX_TURNS; i++) {
      inspector.userTranscript('request ' + i, true);
      inspector.agentTranscript('reply ' + i);
    }
    expect(root.querySelectorAll('.insp-user')).toHaveLength(MAX_TURNS);
    expect(root.querySelectorAll('.insp-agent')).toHaveLength(MAX_TURNS);
    expect(root.querySelector('.insp-transcript')!.textContent).not.toContain('reply 0');
  });

  it('keeps the server selector available whenever disconnected', () => {
    const selector = document.querySelector('.server-selection')!;
    expect(getComputedStyle(selector).display).not.toBe('none');
    setConnected(document.body, true);
    expect(getComputedStyle(selector).display).toBe('none');
    setConnected(document.body, false);
    expect(getComputedStyle(selector).display).not.toBe('none');
  });
});
