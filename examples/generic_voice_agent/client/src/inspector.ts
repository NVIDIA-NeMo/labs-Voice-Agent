/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pipeline inspector: draws what the voice pipeline is doing, from "pipeline-event" server
 * messages (nemo_voice_agent/pipecat/processors/frameworks/pipeline_events.py) and the regular
 * RTVI transcripts. Plain DOM, no framework.
 */

export type PipelineEvent = { type: 'pipeline-event'; event: string; t: number; [key: string]: any };

interface Span { start: number; end: number | null }
interface Check { t: number; complete: boolean; ms: number | null }
interface Tool { id: string; label: string; start: number; end: number | null; ok: boolean; ms: number | null; cancelled: boolean }
interface Ignored { start: number; end: number | null; text: string }
export interface Segment { speaker: string | null; text: string }

interface Turn {
  id: number;
  speaker: string | null;
  text: string;
  partial: string;
  finalized: boolean;
  speech: Span[];
  checks: Check[];
  decision: { t: number; source: string; vadMs: number | null } | null;
  tools: Tool[];
  agent: Span[];
  ignored: Ignored[];
  bargeAt: number | null;
  latencyMs: number | null;
  row: HTMLElement | null;
  bubble: HTMLElement | null;
  /** What each speaker said, in order. One turn can hold several speakers. */
  segments: Segment[];
  /** Transcript and tool log entries of this turn: agent replies, notes, tool calls. */
  nodes: HTMLElement[];
  /** The connection dropped during or after this turn. Later events do not touch it. */
  ended: boolean;
}

/** Turns kept on the page. Older turns leave with their transcript and tool entries. */
export const MAX_TURNS = 40;
const LAYOUT_KEY = 'nemo-inspector';

/**
 * Split a transcript into what each speaker said. With diarization, one transcript can carry
 * several tags: "<speaker_0> Good morning, <speaker_1> Bob!".
 */
export function parseSegments(raw: string): Segment[] {
  const segments: Segment[] = [];
  const tag = /<speaker_(\d+)>/g;
  let speaker: string | null = null;
  let from = 0;
  const add = (piece: string) => {
    const text = piece.replace(/\s+/g, ' ').trim();
    if (!text) return;
    const last = segments[segments.length - 1];
    if (last && last.speaker === speaker) last.text += ` ${text}`;
    else segments.push({ speaker, text });
  };
  for (let match = tag.exec(raw); match; match = tag.exec(raw)) {
    add(raw.slice(from, match.index));
    speaker = match[1];
    from = tag.lastIndex;
  }
  add(raw.slice(from));
  return segments;
}

/** On page load: keep the layout of the last session until the server answers again. */
export function restoreLayout(body: HTMLElement, storage: Storage): void {
  body.classList.toggle('inspector', storage.getItem(LAYOUT_KEY) === '1');
}

/** The server said whether it reports pipeline events. */
export function applyLayout(body: HTMLElement, storage: Storage, enabled: boolean): void {
  body.classList.toggle('inspector', enabled);
  if (enabled) storage.setItem(LAYOUT_KEY, '1');
  else storage.removeItem(LAYOUT_KEY);
}

/**
 * The inspector layout hides the server selector only while connected. Disconnected, also
 * after a reload or a failed connection, the user must be able to choose a server.
 */
export function setConnected(body: HTMLElement, connected: boolean): void {
  body.classList.toggle('connected', connected);
}

const STAGES = ['asr', 'diar', 'turn', 'llm', 'tts', 'tools'] as const;
type Stage = (typeof STAGES)[number];

const el = (tag: string, cls = '', text = ''): HTMLElement => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
};

const shortModel = (name: string | null | undefined): string => (name ? name.split('/').pop()! : '—');
const seconds = (ms: number): string => `${(ms / 1000).toFixed(ms < 9950 ? 2 : 1)} s`;

export class Inspector {
  private root: HTMLElement;
  private transcript!: HTMLElement;
  private timeline!: HTMLElement;
  private toolLog!: HTMLElement;
  private median!: HTMLElement;
  private browserMode!: HTMLElement;
  private chips = new Map<Stage, HTMLElement>();
  private chipTimers = new Map<Stage, number>();

  private turns: Turn[] = [];
  private nextId = 1;
  private clockOffset: number | null = null; // server monotonic seconds minus local seconds
  private botSpeaking = false;
  // Speech that starts while the agent talks is a backchannel or a barge-in. Until the server
  // says which, it is kept here and not shown as a turn.
  private pending: Turn | null = null;
  private agentBubble: HTMLElement | null = null;
  private agentText = '';
  private frame = 0;
  private ticker: number | null = null;
  private redrawAll = false;
  /** Entries shown before the first turn, such as the greeting. They leave with the first expired turn. */
  private unowned: HTMLElement[] = [];
  /** Set by the server's reply; until then, and on a server without events, nothing is drawn. */
  private active = false;

  constructor(root: HTMLElement) {
    this.root = root;
    this.build();
  }

  // ------------------------------------------------------------------ layout

  private build(): void {
    this.root.innerHTML = '';
    const strip = el('div', 'insp-pipeline');
    const labels: Record<Stage, string> = {
      asr: 'ASR', diar: 'Diarization', turn: 'End of turn', llm: 'LLM', tts: 'TTS', tools: 'Tools',
    };
    STAGES.forEach((stage, index) => {
      const chip = el('div', `insp-chip insp-${stage}`);
      chip.append(el('span', 'insp-chip-name', labels[stage]), el('span', 'insp-chip-model', '—'));
      this.chips.set(stage, chip);
      strip.append(chip);
      if (index < STAGES.length - 1) strip.append(el('span', 'insp-arrow', '›'));
    });

    const transcriptBox = el('section', 'insp-panel insp-transcript-panel');
    transcriptBox.append(el('h2', '', 'Live transcript'));
    this.transcript = el('div', 'insp-transcript');
    transcriptBox.append(this.transcript);

    const timelineBox = el('section', 'insp-panel insp-timeline-panel');
    const head = el('h2', '', 'Turn timeline');
    this.median = el('span', 'insp-median');
    head.append(this.median);
    const legend = el('div', 'insp-legend');
    [['user', 'speech'], ['wait', 'end-of-turn check: not done'], ['done', 'end-of-turn check: done'], ['tool', 'tool call'],
      ['tts', 'agent audio'], ['ignored', 'backchannel, ignored'], ['barge', 'barge-in']]
      .forEach(([cls, text]) => {
        const item = el('span', 'insp-legend-item');
        item.append(el('i', `insp-swatch insp-swatch-${cls}`), document.createTextNode(text));
        legend.append(item);
      });
    this.timeline = el('div', 'insp-timeline');
    timelineBox.append(head, legend, this.timeline);

    const toolBox = el('section', 'insp-panel insp-tools-panel');
    const toolHead = el('h2', '', 'Tool calls');
    this.browserMode = el('span', 'insp-median');
    toolHead.append(this.browserMode);
    this.toolLog = el('div', 'insp-toollog');
    toolBox.append(toolHead, this.toolLog);

    this.root.append(strip, transcriptBox, timelineBox, toolBox);
  }

  /** Pipeline description from the server's reply to "pipeline-info". */
  public hello(info: Record<string, any>): void {
    this.active = true;
    const eotNames: Record<string, string> = {
      smart_turn_v3: 'Smart Turn v3', vad: 'ASR + VAD', speech_timeout: 'speech timeout',
    };
    const eot = eotNames[info.end_of_turn] ?? String(info.end_of_turn ?? '—');
    const tools: string[] = Array.isArray(info.tools) ? info.tools : [];
    const set = (stage: Stage, text: string) => {
      const model = this.chips.get(stage)?.querySelector('.insp-chip-model');
      if (model) model.textContent = text;
    };
    set('asr', shortModel(info.asr));
    set('diar', info.diar ? shortModel(info.diar) : 'off');
    // Without diarization, leave the stage out of the strip, with its arrow.
    const diarChip = this.chips.get('diar');
    if (diarChip) {
      diarChip.hidden = !info.diar;
      const arrow = diarChip.nextElementSibling as HTMLElement | null;
      if (arrow) arrow.hidden = !info.diar;
    }
    set('turn', eot);
    set('llm', shortModel(info.llm));
    set('tts', shortModel(info.tts));
    const toolNames = tools.map((name) => name.replace(/^tool_/, ''));
    set('tools', !tools.length ? 'off' : tools.length <= 2 ? toolNames.join(', ') : `${tools.length} tools`);
    const toolChip = this.chips.get('tools');
    if (toolChip) toolChip.title = toolNames.join(', ');
  }

  /** The server does not report pipeline events. */
  public disable(): void {
    this.active = false;
    this.clear();
  }

  /**
   * The connection dropped. Everything in flight ends now, so that bars stop growing and the
   * events of the next session start new rows instead of continuing these.
   */
  public disconnected(): void {
    if (!this.active) return;
    const now = this.now();
    this.pending = null;
    this.botSpeaking = false;
    this.agentBubble = null;
    this.agentText = '';
    this.idleChips();
    for (const turn of this.turns) {
      turn.speech.forEach((s) => { if (s.end === null) s.end = now; });
      turn.agent.forEach((s) => { if (s.end === null) s.end = now; });
      turn.tools.forEach((s) => { if (s.end === null) Object.assign(s, { end: now, ok: false, cancelled: true }); });
      turn.ended = true;
    }
    this.toolLog.querySelectorAll('.insp-running').forEach((line) => {
      line.classList.replace('insp-running', 'insp-cancelled');
      (line.querySelector('.insp-tool-ms') as HTMLElement).textContent = 'disconnected';
    });
    // A turn that got neither words nor an answer leaves no row.
    this.turns.filter((x) => !x.decision && !x.text && !x.tools.length && !x.agent.length).forEach((x) => this.dropTurn(x));
    this.schedule();
  }

  /** No stage is working: stop the chip timers and switch every chip off. */
  private idleChips(): void {
    this.chipTimers.forEach((timer) => window.clearTimeout(timer));
    this.chipTimers.clear();
    this.chips.forEach((chip) => chip.classList.remove('insp-active'));
  }

  public clear(): void {
    this.turns = [];
    this.unowned = [];
    if (this.ticker !== null) window.clearTimeout(this.ticker);
    this.ticker = null;
    this.pending = null;
    this.botSpeaking = false;
    this.agentBubble = null;
    this.agentText = '';
    this.idleChips();
    this.transcript.innerHTML = '';
    this.timeline.innerHTML = '';
    this.toolLog.innerHTML = '';
    this.median.textContent = '';
    this.browserMode.textContent = '';
  }

  // --------------------------------------------------------------- transcripts

  /**
   * RTVI user transcript. Interim text is either the recognizer's next piece (" Sto", "p") or
   * the turn-taking service's running text ("Stop"), which starts with a speaker tag such as
   * "<speaker_1>" when diarization is on. A final transcript replaces both.
   */
  public userTranscript(raw: string, final: boolean): void {
    if (!this.active) return;
    if (/^\(.*\)$/.test(raw.trim())) return; // an ignored backchannel; drawn from its own event
    const tagged = parseSegments(raw);
    const tag = tagged.some((segment) => segment.speaker !== null);
    const body = raw.replace(/<speaker_\d+>\s*/g, '');
    if (!body.trim()) return;
    this.pulse('asr');
    if (tag) this.pulse('diar');
    let turn: Turn;
    if (final) {
      if (this.pending) this.promote();
      const last = this.turns[this.turns.length - 1];
      // The final transcript and the end-of-turn decision arrive together, in either order.
      turn = this.listeningTurn(false)
        ?? (last && !last.finalized && !last.ended && !last.agent.length && !last.tools.length ? last : this.newTurn());
      turn.text = body.trim();
      turn.segments = tagged;
      turn.finalized = true;
    } else {
      turn = this.pending ?? this.listeningTurn(true)!;
      // Without diarization the running text carries no tag. It is then told apart from a
      // new piece by repeating the start of what is already shown, and is not added again.
      const flat = (text: string) => text.replace(/\s+/g, ' ').trim();
      const repeats = !/^\s/.test(body) && flat(turn.partial).startsWith(flat(body));
      if (tag) turn.partial = body;
      else if (!repeats) turn.partial += body;
      turn.text = turn.partial.trim();
      turn.segments = tag ? tagged : [{ speaker: turn.speaker, text: turn.text }];
    }
    if (tag) turn.speaker = tagged.find((segment) => segment.speaker !== null)!.speaker;
    if (turn !== this.pending) this.showBubble(turn);
    this.schedule();
  }

  private showBubble(turn: Turn): void {
    if (!turn.text) return;
    if (!turn.bubble) {
      turn.bubble = el('div', 'insp-line insp-user');
      turn.bubble.append(el('span', 'insp-who'), el('span', 'insp-text'));
      this.transcript.append(turn.bubble);
      this.agentBubble = null;
    }
    const segments = turn.segments.length ? turn.segments : [{ speaker: turn.speaker, text: turn.text }];
    const who = turn.bubble.querySelector('.insp-who') as HTMLElement;
    who.textContent = this.speakerLabel(segments[0].speaker ?? turn.speaker);
    who.dataset.speaker = segments[0].speaker ?? turn.speaker ?? '0';
    // A change of speaker inside the turn gets its own label in front of what that speaker said.
    const text = turn.bubble.querySelector('.insp-text') as HTMLElement;
    text.textContent = '';
    segments.forEach((segment, index) => {
      if (index > 0) {
        const label = el('span', 'insp-who insp-who-inline', this.speakerLabel(segment.speaker));
        label.dataset.speaker = segment.speaker ?? '0';
        text.append(' ', label, ' ');
      }
      text.append(segment.text);
    });
    turn.bubble.classList.toggle('insp-partial', !turn.finalized);
    this.scrollTranscript();
  }

  private speakerLabel(speaker: string | null): string {
    return speaker != null ? `Speaker ${speaker}` : 'User';
  }

  /** Label of a timeline row: every speaker of the turn. */
  private speakerName(turn: Turn): string {
    const speakers = [...new Set(turn.segments.map((segment) => segment.speaker).filter((x) => x !== null))];
    return speakers.length > 1 ? `Speakers ${speakers.join(', ')}` : this.speakerLabel(turn.speaker);
  }

  /** Attach a transcript or tool log entry to the turn it belongs to, so that it expires with it. */
  private own(node: HTMLElement, turn: Turn | null = this.respondingTurn() ?? this.turns[this.turns.length - 1] ?? null): void {
    if (turn) turn.nodes.push(node);
    else this.unowned.push(node);
  }

  public agentStarted(): void {
    this.agentBubble = null;
    this.agentText = '';
  }

  public agentTranscript(text: string): void {
    if (!this.active || !text) return;
    if (!this.agentBubble) {
      this.agentBubble = el('div', 'insp-line insp-agent');
      this.agentBubble.append(el('span', 'insp-who', 'Agent'), el('span', 'insp-text'));
      this.transcript.append(this.agentBubble);
      this.own(this.agentBubble);
      this.agentText = '';
    }
    this.agentText += (this.agentText && !/^\s/.test(text) ? ' ' : '') + text;
    (this.agentBubble.querySelector('.insp-text') as HTMLElement).textContent = this.agentText.trim();
    this.scrollTranscript();
  }

  private note(text: string, cls: string): void {
    const node = el('div', `insp-note ${cls}`, text);
    this.transcript.append(node);
    this.own(node);
    this.scrollTranscript();
  }

  private scrollTranscript(): void {
    this.transcript.scrollTop = this.transcript.scrollHeight;
  }

  // -------------------------------------------------------------------- events

  public handle(event: PipelineEvent): void {
    if (!this.active) return;
    const local = performance.now() / 1000;
    this.clockOffset = this.clockOffset === null ? event.t - local : Math.max(this.clockOffset, event.t - local);
    const t = event.t;
    const last = this.turns[this.turns.length - 1];

    switch (event.event) {
      case 'vad.start': {
        this.pulse('asr');
        if (this.botSpeaking) {
          this.pending = this.pending ?? this.makeTurn();
          if (!this.pending.speech.some((x) => x.end === null)) this.pending.speech.push({ start: t, end: null });
        } else {
          const turn = this.listeningTurn(true)!;
          if (this.pending) {
            // Speech over the agent that is still undecided, such as a cough or the first words
            // of this utterance, belongs to the turn that starts now.
            const earlier = this.pending;
            this.pending = null;
            turn.speech.push(...earlier.speech);
            turn.speech.sort((a, b) => a.start - b.start);
            turn.checks.push(...earlier.checks);
            if (!turn.text && earlier.text) {
              Object.assign(turn, { text: earlier.text, partial: earlier.partial, segments: earlier.segments, speaker: earlier.speaker });
              this.showBubble(turn);
            }
          }
          if (!turn.speech.some((x) => x.end === null)) turn.speech.push({ start: t, end: null });
        }
        break;
      }
      case 'vad.stop': {
        const open = this.pending?.speech.find((x) => x.end === null)
          ?? this.listeningTurn(false)?.speech.find((x) => x.end === null);
        if (open) open.end = t;
        break;
      }
      case 'eot.check': {
        this.pulse('turn');
        (this.pending ?? this.listeningTurn(false))?.checks
          .push({ t, complete: !!event.complete, ms: event.inference_ms ?? null });
        break;
      }
      case 'eot.decision': {
        this.pulse('turn');
        if (this.pending) this.promote();
        const turn = this.listeningTurn(true)!;
        turn.speech.forEach((x) => { if (x.end === null) x.end = t; });
        turn.decision = { t, source: event.source, vadMs: event.vad_stop_to_decision_ms ?? null };
        this.showBubble(turn);
        this.hold('llm', true);
        break;
      }
      case 'backchannel.ignored': {
        // Usually the speech is still pending. If it began just after the agent's audio ended,
        // it opened a turn of its own, which is withdrawn here.
        const stray = this.listeningTurn(false);
        const source = this.pending ?? (stray && !stray.finalized ? stray : null);
        const first = source?.speech[0];
        const span: Ignored = {
          start: first?.start ?? t - 0.4,
          end: source?.speech[source.speech.length - 1]?.end ?? t,
          text: event.text || 'backchannel',
        };
        if (source && source === stray) this.dropTurn(stray);
        this.pending = null;
        this.respondingTurn()?.ignored.push(span);
        this.note(`“${span.text}” — backchannel, ignored`, 'insp-note-ignored');
        break;
      }
      case 'barge_in': {
        // The turn whose audio was cut is the latest one that has agent audio.
        const cut = [...this.turns].reverse().find((x) => x.agent.length && !x.ended);
        if (cut) cut.bargeAt = t;
        this.agentBubble?.classList.add('insp-interrupted');
        this.agentBubble = null; // the next reply starts a new line
        if (this.pending) this.promote();
        const last = this.turns[this.turns.length - 1];
        if (!last || last === cut) this.newTurn().speech.push({ start: t - 0.5, end: null });
        this.note('barge-in — agent stopped', 'insp-note-barge');
        break;
      }
      case 'tool.start': {
        this.hold('tools', true);
        const turn = this.respondingTurn() ?? this.newTurn();
        const label = this.toolLabel(event.name, event.arguments || {});
        turn.tools.push({ id: event.id, label, start: t, end: null, ok: true, ms: null, cancelled: false });
        const line = el('div', 'insp-tool-line insp-running');
        this.own(line, turn);
        line.dataset.id = event.id;
        line.append(el('span', 'insp-tool-name', label), el('span', 'insp-tool-ms', '…'));
        this.toolLog.append(line);
        this.toolLog.scrollTop = this.toolLog.scrollHeight;
        break;
      }
      case 'tool.end': {
        this.hold('tools', false);
        const tool = this.turns.flatMap((x) => x.tools).find((x) => x.id === event.id);
        if (tool && tool.end !== null) break; // ended with a connection that dropped
        if (tool) Object.assign(tool, { end: t, ok: !!event.ok, ms: event.ms, cancelled: !!event.cancelled });
        const line = Array.from(this.toolLog.children).find((c) => (c as HTMLElement).dataset.id === event.id) as HTMLElement;
        if (line) {
          line.classList.remove('insp-running');
          line.classList.add(event.ok ? 'insp-ok' : event.cancelled ? 'insp-cancelled' : 'insp-error');
          (line.querySelector('.insp-tool-ms') as HTMLElement).textContent = event.cancelled
            ? 'cancelled' : `${event.ms} ms ${event.ok ? '✓' : '✗'}`;
          if (event.error) line.title = event.error;
        }
        if (event.browser) {
          this.browserMode.textContent = event.browser === 'cdp' ? 'browser: visible Chrome' : 'browser: headless Chromium';
        }
        break;
      }
      case 'bot.start': {
        this.botSpeaking = true;
        this.hold('llm', false);
        this.hold('tts', true);
        const turn = this.respondingTurn() ?? last;
        if (turn && !turn.ended) {
          turn.agent.push({ start: t, end: null });
          if (turn.latencyMs === null && turn.decision) {
            turn.latencyMs = (t - turn.decision.t) * 1000 + (turn.decision.vadMs ?? 0);
            this.updateMedian();
          }
        }
        break;
      }
      case 'bot.stop': {
        this.botSpeaking = false;
        this.hold('tts', false);
        this.turns.forEach((x) => x.agent.forEach((s) => { if (s.end === null) s.end = t; }));
        break;
      }
    }
    this.schedule();
  }

  private toolLabel(name: string, args: Record<string, any>): string {
    if (name !== 'tool_browser') return `${name.replace(/^tool_/, '')} ${JSON.stringify(args).slice(0, 60)}`;
    const target = String(args.target || '').replace(/^css=/, '').replace(/^https?:\/\//, '');
    let label = `browser.${args.action || '?'}`;
    if (target) label += ` ${target.length > 44 ? target.slice(0, 43) + '…' : target}`;
    if (args.action === 'type' && args.text) label += ` “${String(args.text).slice(0, 26)}…”`;
    return label;
  }

  // ---------------------------------------------------------------------- turns

  private makeTurn(): Turn {
    return {
      id: this.nextId++, speaker: null, text: '', partial: '', finalized: false, speech: [], checks: [],
      decision: null, tools: [], agent: [], ignored: [], bargeAt: null, latencyMs: null, row: null, bubble: null,
      segments: [], nodes: [], ended: false,
    };
  }

  /** Pending speech turned out to be a real turn. */
  private promote(): void {
    if (!this.pending) return;
    this.turns.push(this.pending);
    this.showBubble(this.pending);
    this.pending = null;
    this.trim();
  }

  private newTurn(): Turn {
    const turn = this.makeTurn();
    this.turns.push(turn);
    this.trim();
    return turn;
  }

  /** Keep the latest MAX_TURNS turns. An expired turn takes its transcript and tool entries along. */
  private trim(): void {
    while (this.turns.length > MAX_TURNS) {
      this.removeNodes(this.turns.shift()!);
      this.unowned.forEach((node) => node.remove());
      this.unowned = [];
    }
  }

  private removeNodes(turn: Turn): void {
    turn.row?.remove();
    turn.bubble?.remove();
    turn.nodes.forEach((node) => node.remove());
    if (this.agentBubble && !this.agentBubble.isConnected) this.agentBubble = null;
  }

  /** The turn the user is still speaking in (no end-of-turn decision yet). */
  private listeningTurn(create: boolean): Turn | null {
    const last = this.turns[this.turns.length - 1];
    if (last && !last.decision && !last.ended) return last;
    return create ? this.newTurn() : null;
  }

  private dropTurn(turn: Turn): void {
    this.removeNodes(turn);
    this.turns = this.turns.filter((x) => x !== turn);
  }

  /** The latest turn the agent is answering. */
  private respondingTurn(): Turn | null {
    for (let i = this.turns.length - 1; i >= 0; i--) {
      if (this.turns[i].ended) return null; // a turn of a connection that dropped
      if (this.turns[i].decision) return this.turns[i];
    }
    return null;
  }

  private updateMedian(): void {
    const values = this.turns.map((x) => x.latencyMs).filter((x): x is number => x !== null).sort((a, b) => a - b);
    if (!values.length) return;
    const mid = values.length >> 1;
    const median = values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
    this.median.textContent = `median response ${seconds(median)} · ${values.length} turn${values.length > 1 ? 's' : ''}`;
  }

  // ------------------------------------------------------------------ rendering

  private pulse(stage: Stage): void {
    const chip = this.chips.get(stage);
    if (!chip) return;
    chip.classList.add('insp-active');
    window.clearTimeout(this.chipTimers.get(stage));
    this.chipTimers.set(stage, window.setTimeout(() => chip.classList.remove('insp-active'), 450));
  }

  private hold(stage: Stage, on: boolean): void {
    window.clearTimeout(this.chipTimers.get(stage));
    this.chips.get(stage)?.classList.toggle('insp-active', on);
  }

  private now(): number {
    return performance.now() / 1000 + (this.clockOffset ?? 0);
  }

  private static open(turn: Turn): boolean {
    return [...turn.speech, ...turn.agent, ...turn.tools].some((s) => s.end === null);
  }

  /** Something on the page still changes with time: a bar that grows, or speech that may yet be dropped. */
  private moving(): boolean {
    return !!this.pending || this.turns.some((x) => Inspector.open(x)
      || (!x.decision && !x.text && !x.tools.length && x.speech.length > 0));
  }

  /**
   * Draw on the next animation frame. An event redraws every row. While bars grow, only the
   * rows that grow are redrawn, about fifteen times a second, and drawing stops when nothing moves.
   */
  private schedule(everything = true): void {
    this.redrawAll = this.redrawAll || everything;
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      const everyRow = this.redrawAll;
      this.redrawAll = false;
      this.render(everyRow);
      if (this.moving() && this.ticker === null) {
        this.ticker = window.setTimeout(() => {
          this.ticker = null;
          this.schedule(false);
        }, 60);
      }
    });
  }

  private render(everyRow: boolean): void {
    const now = this.now();
    // Speech over the agent that became neither a turn nor a backchannel, such as a cough.
    if (this.pending && this.pending.speech.length
      && this.pending.speech.every((s) => s.end !== null && now - s.end > 4)) this.pending = null;
    // Noise that opened a VAD segment but never became words does not get a row.
    this.turns
      .filter((x) => !x.decision && !x.text && !x.tools.length && x.speech.length
        && x.speech.every((s) => s.end !== null && now - s.end > 4))
      .forEach((x) => this.dropTurn(x));
    for (const turn of this.turns) {
      if (!everyRow && turn.row && !Inspector.open(turn)) continue;
      const points = [
        ...turn.speech.flatMap((s) => [s.start, s.end ?? now]),
        ...turn.agent.flatMap((s) => [s.start, s.end ?? now]),
        ...turn.tools.flatMap((s) => [s.start, s.end ?? now]),
        ...turn.ignored.flatMap((s) => [s.start, s.end ?? now]),
        ...(turn.decision ? [turn.decision.t] : []),
      ];
      if (!points.length) continue;
      if (!turn.row) {
        turn.row = el('div', 'insp-row');
        turn.row.append(el('div', 'insp-row-head'), el('div', 'insp-lanes'), el('div', 'insp-latency'));
        this.timeline.append(turn.row);
        this.timeline.scrollTop = this.timeline.scrollHeight;
      }
      const t0 = Math.min(...points) - 0.15;
      const span = Math.max(6, Math.max(...points) - t0 + 0.4);
      const pct = (t: number) => `${(((t - t0) / span) * 100).toFixed(2)}%`;
      const width = (a: number, b: number) => `${Math.max(0.6, ((b - a) / span) * 100).toFixed(2)}%`;
      const bar = (cls: string, a: number, b: number, label = '') => {
        const node = el('div', `insp-bar ${cls}`, label);
        node.style.left = pct(a);
        node.style.width = width(a, b);
        return node;
      };
      const mark = (cls: string, t: number, label: string) => {
        const node = el('div', `insp-mark ${cls}`);
        node.style.left = pct(t);
        node.append(el('span', '', label));
        return node;
      };

      const head = turn.row.children[0] as HTMLElement;
      head.innerHTML = '';
      const chip = el('span', 'insp-who', this.speakerName(turn));
      chip.dataset.speaker = turn.speaker ?? '0';
      head.append(chip, el('span', 'insp-row-text', turn.text));

      const lanes = turn.row.children[1] as HTMLElement;
      lanes.innerHTML = '';
      const userLane = el('div', 'insp-lane');
      const agentLane = el('div', 'insp-lane');
      userLane.append(el('span', 'insp-lane-name', 'user'));
      agentLane.append(el('span', 'insp-lane-name', 'agent'));
      turn.speech.forEach((s) => userLane.append(bar('insp-bar-user', s.start, s.end ?? now)));
      turn.checks.forEach((c) => userLane.append(mark(
        c.complete ? 'insp-mark-done' : 'insp-mark-wait', c.t,
        `${c.complete ? '✓' : '✗'}${c.ms != null ? ` ${Math.round(c.ms)} ms` : ''}`,
      )));
      if (turn.decision && turn.decision.source !== 'smart_turn_v3') {
        const sources: Record<string, string> = { silence_timeout: 'silence timeout', asr_eou: 'ASR end of utterance' };
        userLane.append(mark('insp-mark-timeout', turn.decision.t, sources[turn.decision.source] ?? 'end of turn'));
      }
      turn.ignored.forEach((s) => userLane.append(bar('insp-bar-ignored', s.start, s.end ?? now, `${s.text} · ignored`)));
      turn.tools.forEach((s) => agentLane.append(bar(`insp-bar-tool${s.ok ? '' : s.cancelled ? ' insp-bar-cancelled' : ' insp-bar-error'}`, s.start, s.end ?? now, s.label.replace(/^browser\./, '').split(' ')[0])));
      turn.agent.forEach((s) => agentLane.append(bar('insp-bar-tts', s.start, s.end ?? now)));
      if (turn.bargeAt !== null) {
        const node = mark('insp-mark-barge', turn.bargeAt, 'barge-in');
        if ((turn.bargeAt - t0) / span > 0.85) node.classList.add('insp-mark-flip');
        agentLane.append(node);
      }
      lanes.append(userLane, agentLane);

      const latency = turn.row.children[2] as HTMLElement;
      latency.innerHTML = '';
      if (turn.latencyMs !== null) {
        latency.append(el('div', 'insp-latency-value', seconds(turn.latencyMs)));
        const toolMs = turn.tools.reduce((sum, x) => sum + (x.ms ?? 0), 0);
        const first = turn.agent[0]?.start ?? Infinity;
        const before = turn.tools.filter((x) => x.start < first).length;
        latency.append(el('div', 'insp-latency-note', before ? `incl. ${before} tool call${before > 1 ? 's' : ''}, ${seconds(toolMs)}` : 'VAD stop → first audio'));
      } else if (turn.decision) {
        latency.append(el('div', 'insp-latency-note', 'thinking…'));
      } else {
        latency.append(el('div', 'insp-latency-note', 'listening…'));
      }
    }
  }
}
