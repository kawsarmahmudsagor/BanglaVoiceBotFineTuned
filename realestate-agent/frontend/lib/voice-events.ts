'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { useVoiceSession } from '@/components/voice/voice-session-provider';
import type { ListingOffer } from '@/lib/types';

// A result is held until the agent next *starts* speaking: the reply presenting it. The tool sends its
// result before the agent has said a word about it. The timer is only a safety net (e.g. a reply that
// was dropped and never spoken).
const FALLBACK_REVEAL_MS = 60_000;
// After the agent stops speaking, so the goodbye's last audio has played here too.
const AFTER_SPEECH_MS = 600;
// Ends the call even if the agent still shows as speaking (a stuck state).
const MAX_END_WAIT_MS = 15_000;
const BOOKING_RESULT_TIMEOUT_MS = 15_000;

export type PropertyType = 'apartment' | 'studio' | 'duplex' | 'commercial' | 'plot';

export interface ApartmentCardData {
  id: string;
  title: string;
  address_line: string;
  city: string;
  neighborhood: string | null;
  price: number;
  listing_type: 'rent' | 'sale';
  property_type: PropertyType;
  bedrooms: number;
  bathrooms: number;
  sqft: number | null;
  amenities: string[];
  image_url: string | null;
  /** Full ordered gallery, cover first. */
  images?: string[] | null;
  /** The listing's live offers (search_apartments adds them). */
  offers?: ListingOffer[];
}

export interface ShortlistResult {
  /** Unique per result within one hook, even when two searches return the same cards. */
  id: number;
  cards: ApartmentCardData[];
  /** Epoch ms when the result was revealed; places it in the transcript after the turn it belongs to. */
  revealedAt: number;
}

export interface UseApartmentShortlistReturn {
  /** Every result shown this call, oldest first. */
  results: ShortlistResult[];
  /** Dismisses one result (local UI state only). Later results still show. */
  dismiss: (id: number) => void;
}

/**
 * Holds items until the agent starts speaking (or gives up on the reply), then reveals them in order.
 * `speakingNow` tells whether to skip the wait (the reply presenting the item is already playing).
 */
function useRevealGate<T>(reveal: (items: T[]) => void) {
  const { agentState, connection } = useVoiceSession();
  const pending = useRef<T[]>([]);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const stateRef = useRef(agentState);
  stateRef.current = agentState;
  const revealRef = useRef(reveal);
  revealRef.current = reveal;

  const flush = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    const due = pending.current;
    pending.current = [];
    if (due.length > 0) revealRef.current(due);
  }, []);

  const hold = useCallback(
    (item: T) => {
      pending.current.push(item);
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(flush, FALLBACK_REVEAL_MS);
    },
    [flush]
  );

  const clear = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    pending.current = [];
  }, []);

  const prev = useRef(agentState);
  useEffect(() => {
    const before = prev.current;
    prev.current = agentState;
    const startedSpeaking = agentState === 'speaking' && before !== 'speaking';
    // The reply was dropped: no speaking transition is coming.
    const gaveUp = agentState === 'listening' && before === 'thinking';
    if (startedSpeaking || gaveUp) flush();
  }, [agentState, flush]);

  // A new call starts clean.
  useEffect(() => {
    if (connection === 'connecting') clear();
  }, [connection, clear]);

  useEffect(() => clear, [clear]);

  return { hold, speakingNow: () => stateRef.current === 'speaking', connection };
}

/** Shared by the shortlist and listing-focus hooks: events of one type become revealed results. */
function useCardResults(
  type: 'shortlist' | 'listing_focus',
  toBatch: (ev: { items?: ApartmentCardData[]; card?: ApartmentCardData }) => ApartmentCardData[],
  skipWait: boolean
): UseApartmentShortlistReturn {
  const { subscribe, connection } = useVoiceSession();
  const [results, setResults] = useState<ShortlistResult[]>([]);
  const nextId = useRef(0);

  const show = useCallback((batches: ApartmentCardData[][]) => {
    const queued = batches.filter((cards) => cards.length > 0);
    if (queued.length === 0) return;
    const now = Date.now();
    setResults((prev) => [
      ...prev,
      ...queued.map((cards) => ({ id: ++nextId.current, cards, revealedAt: now })),
    ]);
  }, []);

  const { hold, speakingNow } = useRevealGate<ApartmentCardData[]>(show);

  useEffect(() => {
    if (connection === 'connecting') setResults([]);
  }, [connection]);

  useEffect(
    () =>
      subscribe(type, (ev) => {
        const cards = toBatch(ev);
        // A focus sent while its reply is already playing shows now.
        if (skipWait && speakingNow()) show([cards]);
        else hold(cards);
      }),
    // toBatch/skipWait are constants per call site.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [subscribe, type, hold, show]
  );

  return { results, dismiss: (id) => setResults((prev) => prev.filter((r) => r.id !== id)) };
}

const itemsOf = (ev: { items?: ApartmentCardData[] }) => (Array.isArray(ev.items) ? ev.items : []);
const cardOf = (ev: { card?: ApartmentCardData }) => (ev.card ? [ev.card] : []);

/** Search results (several cards), each shown from the moment the agent starts speaking the reply that presents it. */
export function useShortlist(): UseApartmentShortlistReturn {
  return useCardResults('shortlist', itemsOf, false);
}

/** The single listing a reply is about (one card per result), shown while that reply plays. */
export function useListingFocus(): UseApartmentShortlistReturn {
  return useCardResults('listing_focus', cardOf, true);
}

export type BookingFormState = 'collecting' | 'review' | 'booking' | 'booked';

/** The viewing booking form as the agent last sent it. */
export interface BookingFormData {
  form_id: string;
  state: BookingFormState;
  /** Bumped by the agent on every change. */
  revision: number;
  full_name: string | null;
  /** Local format, e.g. "01711234567". */
  phone: string | null;
  property_title: string | null;
  /** ISO 8601 with the agency's offset. */
  proposed_datetime: string | null;
  /** Field ("full_name", "phone", "form", ...) -> message. */
  errors: Record<string, string>;
}

export interface BookingFormEntry {
  form: BookingFormData;
  /** Epoch ms when the form first arrived: pins the card to the turn it appeared in. */
  revealedAt: number;
  /** Epoch ms of the latest change shown, so the call overlay can bring the form back on top. */
  updatedAt: number;
}

export interface BookingResult {
  ok: boolean;
  errors: Record<string, string>;
}

export interface UseBookingFormReturn {
  /** Every form the agent opened this call, oldest first, each at its latest state. */
  forms: BookingFormEntry[];
  /** The newest form, or null. */
  form: BookingFormData | null;
  /** Sends the typed name and phone; resolves with the server's verdict, rejects after 15 s without one. */
  submit: (values: Record<string, unknown>, formId?: string) => Promise<BookingResult>;
  /** Presses Confirm on the form under review. */
  confirm: (formId?: string) => Promise<BookingResult>;
  /** Goes back to editing a form under review. */
  edit: (formId?: string) => Promise<BookingResult>;
}

/** The booking forms the agent opened, and the commands the form's buttons send. */
export function useBookingForm(): UseBookingFormReturn {
  const { subscribe, send, connection } = useVoiceSession();
  const [forms, setForms] = useState<BookingFormEntry[]>([]);
  // Like a shortlist, a new form waits for the agent's voice; updates to a form on screen apply at once.
  const shown = useRef(new Set<string>());
  const formsRef = useRef(forms);
  formsRef.current = forms;

  const upsert = useCallback((form: BookingFormData) => {
    shown.current.add(form.form_id);
    setForms((prev) => {
      const index = prev.findIndex((entry) => entry.form.form_id === form.form_id);
      const now = Date.now();
      if (index === -1) return [...prev, { form, revealedAt: now, updatedAt: now }];
      // An event that arrives late must not undo a newer state.
      if (form.revision < prev[index].form.revision) return prev;
      const next = [...prev];
      const changed = form.revision > prev[index].form.revision;
      next[index] = { ...prev[index], form, updatedAt: changed ? now : prev[index].updatedAt };
      return next;
    });
  }, []);

  const { hold, speakingNow } = useRevealGate<BookingFormData>((held) => held.forEach(upsert));

  useEffect(() => {
    if (connection === 'connecting') {
      shown.current.clear();
      setForms([]);
    }
  }, [connection]);

  useEffect(
    () =>
      subscribe('booking_form', (ev: { form: BookingFormData }) => {
        const form = ev.form;
        if (!form) return;
        // Already on screen, or the agent is mid-reply: no transition to wait for.
        if (shown.current.has(form.form_id) || speakingNow()) upsert(form);
        else hold(form);
      }),
    [subscribe, hold, upsert, speakingNow]
  );

  const request = useCallback(
    (
      type: 'booking_form_submit' | 'booking_form_confirm' | 'booking_form_edit',
      values: Record<string, unknown>,
      formId?: string
    ) =>
      new Promise<BookingResult>((resolve, reject) => {
        const latest = formsRef.current[formsRef.current.length - 1]?.form.form_id;
        const form_id = formId ?? (values.form_id as string | undefined) ?? latest;
        if (!form_id) {
          reject(new Error('There is no booking form to act on.'));
          return;
        }
        let off = () => {};
        const timer = setTimeout(() => {
          off();
          reject(new Error('The booking request timed out.'));
        }, BOOKING_RESULT_TIMEOUT_MS);
        off = subscribe(
          'booking_form_result',
          (ev: { ok: boolean; errors?: Record<string, string> }) => {
            clearTimeout(timer);
            off();
            resolve({ ok: ev.ok, errors: ev.errors ?? {} });
          }
        );
        send({ type, values: { ...values, form_id } } as Parameters<typeof send>[0]);
      }),
    [subscribe, send]
  );

  return {
    forms,
    form: forms.length > 0 ? forms[forms.length - 1].form : null,
    submit: (values, formId) => request('booking_form_submit', values, formId),
    confirm: (formId) => request('booking_form_confirm', {}, formId),
    edit: (formId) => request('booking_form_edit', {}, formId),
  };
}

/**
 * Ends the call when the agent asks to, after its goodbye: waits until the agent is no longer speaking
 * before calling `onEnd`, the same handler as the End call button.
 */
export function useEndCall(onEnd: (reason?: string) => void): void {
  const { subscribe, agentState } = useVoiceSession();
  const [requested, setRequested] = useState<string | null>(null);
  // The goodbye is still being generated when end_call arrives mid-"thinking": wait until it has played.
  const [awaitingSpeech, setAwaitingSpeech] = useState(false);
  const onEndRef = useRef(onEnd);
  onEndRef.current = onEnd;
  const reasonRef = useRef<string | undefined>(undefined);
  const agentStateRef = useRef(agentState);
  agentStateRef.current = agentState;

  const finish = useCallback(() => {
    setRequested(null);
    setAwaitingSpeech(false);
    onEndRef.current(reasonRef.current);
  }, []);

  useEffect(
    () =>
      subscribe('end_call', (ev: { reason?: string }) => {
        reasonRef.current = ev.reason;
        setAwaitingSpeech(agentStateRef.current === 'thinking');
        setRequested(ev.reason ?? 'end_call');
      }),
    [subscribe]
  );

  useEffect(() => {
    if (requested !== null && awaitingSpeech && agentState === 'speaking') setAwaitingSpeech(false);
  }, [requested, awaitingSpeech, agentState]);

  useEffect(() => {
    if (requested === null) return;
    const timer = setTimeout(finish, MAX_END_WAIT_MS);
    return () => clearTimeout(timer);
  }, [requested, finish]);

  useEffect(() => {
    if (requested === null || awaitingSpeech || agentState === 'speaking') return;
    const timer = setTimeout(finish, AFTER_SPEECH_MS);
    return () => clearTimeout(timer);
  }, [requested, awaitingSpeech, agentState, finish]);
}
