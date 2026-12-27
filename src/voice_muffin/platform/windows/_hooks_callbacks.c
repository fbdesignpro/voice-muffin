/* SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro) */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "_hooks_callbacks.h"


static PVOID volatile voice_muffin_active_payload = NULL;


static VoiceMuffinHookPayload *
voice_muffin_get_active_payload(void)
{
    return (VoiceMuffinHookPayload *)InterlockedCompareExchangePointer(
        &voice_muffin_active_payload,
        NULL,
        NULL
    );
}


void
voice_muffin_activate_payload(VoiceMuffinHookPayload *payload)
{
    InterlockedExchangePointer(&voice_muffin_active_payload, payload);
}


void
voice_muffin_deactivate_payload(VoiceMuffinHookPayload *payload)
{
    InterlockedCompareExchangePointer(&voice_muffin_active_payload, NULL, payload);
}


static void
voice_muffin_record(volatile LONG64 *counter, VoiceMuffinHookPayload *payload)
{
    AcquireSRWLockExclusive(&payload->observation_lock);
    InterlockedIncrement64(counter);
    InterlockedIncrement64(&payload->generation);
    ReleaseSRWLockExclusive(&payload->observation_lock);
}

static void
voice_muffin_record_pointer(
    VoiceMuffinHookPayload *payload, DWORD kind, DWORD button,
    DWORD timestamp_ms, LONG x, LONG y
)
{
    VoiceMuffinPointerEvent *slot;
    AcquireSRWLockExclusive(&payload->observation_lock);
    if (kind == 1) {
        InterlockedIncrement64(&payload->mouse_button_count);
        InterlockedIncrement64(&payload->generation);
    }
    else if (kind == 3) {
        InterlockedIncrement64(&payload->mouse_wheel_count);
        InterlockedIncrement64(&payload->generation);
    }
    ++payload->pointer_sequence;
    if (payload->pointer_sequence > VOICE_MUFFIN_POINTER_CAPACITY) {
        ++payload->pointer_overflow;
    }
    slot = &payload->pointer_events[
        (payload->pointer_sequence - 1) % VOICE_MUFFIN_POINTER_CAPACITY
    ];
    slot->sequence = payload->pointer_sequence;
    slot->kind = kind;
    slot->button = button;
    slot->timestamp_ms = timestamp_ms;
    slot->x = x;
    slot->y = y;
    ReleaseSRWLockExclusive(&payload->observation_lock);
}


static int
voice_muffin_is_keyboard_down(WPARAM w_param)
{
    return w_param == WM_KEYDOWN || w_param == WM_SYSKEYDOWN;
}


/* Keep the input path allocation-free; the worker drains these daily buckets. */
void
voice_muffin_record_physical(VoiceMuffinHookPayload *payload, DWORD flags, DWORD day)
{
    int index, empty = -1;
    if (!payload->physical_enabled || (flags & LLKHF_INJECTED)) return;
    AcquireSRWLockExclusive(&payload->observation_lock);
    for (index = 0; index < VOICE_MUFFIN_PHYSICAL_DAY_CAPACITY; ++index) {
        VoiceMuffinPhysicalDay *slot = &payload->physical_days[index];
        if (slot->day == day) {
            ++slot->count;
            ReleaseSRWLockExclusive(&payload->observation_lock);
            return;
        }
        if (slot->count == 0 && empty < 0) empty = index;
    }
    if (empty >= 0) {
        payload->physical_days[empty].day = day;
        payload->physical_days[empty].count = 1;
    }
    else {
        /* A stalled sampler must report lost evidence instead of hiding overflow. */
        ++payload->physical_overflow;
    }
    ReleaseSRWLockExclusive(&payload->observation_lock);
}


static int
voice_muffin_is_mouse_button_down(WPARAM w_param)
{
    return w_param == WM_LBUTTONDOWN ||
           w_param == WM_RBUTTONDOWN ||
           w_param == WM_MBUTTONDOWN ||
           w_param == WM_XBUTTONDOWN;
}

static int
voice_muffin_is_mouse_button_up(WPARAM w_param)
{
    return w_param == WM_LBUTTONUP ||
           w_param == WM_RBUTTONUP ||
           w_param == WM_MBUTTONUP ||
           w_param == WM_XBUTTONUP;
}

static DWORD
voice_muffin_mouse_button(WPARAM w_param)
{
    if (w_param == WM_LBUTTONDOWN || w_param == WM_LBUTTONUP) return 1;
    if (w_param == WM_RBUTTONDOWN || w_param == WM_RBUTTONUP) return 2;
    if (w_param == WM_MBUTTONDOWN || w_param == WM_MBUTTONUP) return 3;
    if (w_param == WM_XBUTTONDOWN || w_param == WM_XBUTTONUP) return 4;
    return 0;
}


static int
voice_muffin_is_mouse_wheel(WPARAM w_param)
{
    return w_param == WM_MOUSEWHEEL || w_param == WM_MOUSEHWHEEL;
}


static LRESULT
voice_muffin_call_next_windows(int n_code, WPARAM w_param, LPARAM l_param)
{
    return CallNextHookEx(NULL, n_code, w_param, l_param);
}


LRESULT
voice_muffin_keyboard_callback_core(
    int n_code,
    WPARAM w_param,
    LPARAM l_param,
    VoiceMuffinCallNext call_next
)
{
    if (n_code < 0) {
        return call_next(n_code, w_param, l_param);
    }

    {
        VoiceMuffinHookPayload *payload = voice_muffin_get_active_payload();
        if (payload != NULL && voice_muffin_is_keyboard_down(w_param)) {
            const KBDLLHOOKSTRUCT *event = (const KBDLLHOOKSTRUCT *)l_param;
            if (event != NULL) {
                if (payload->physical_enabled && !(event->flags & LLKHF_INJECTED)) {
                    SYSTEMTIME local;
                    GetLocalTime(&local);
                    voice_muffin_record_physical(payload, event->flags,
                        local.wYear * 10000 + local.wMonth * 100 + local.wDay);
                }
                /* Context invalidation intentionally includes other injected input. */
                if (payload->context_enabled && event->dwExtraInfo != payload->marker) {
                    voice_muffin_record(&payload->keyboard_count, payload);
                }
            }
        }
    }
    return call_next(n_code, w_param, l_param);
}


LRESULT
voice_muffin_mouse_callback_core(
    int n_code,
    WPARAM w_param,
    LPARAM l_param,
    VoiceMuffinCallNext call_next
)
{
    if (n_code < 0) {
        return call_next(n_code, w_param, l_param);
    }

    {
        VoiceMuffinHookPayload *payload = voice_muffin_get_active_payload();
        if (payload != NULL && payload->context_enabled &&
            (voice_muffin_is_mouse_button_down(w_param) ||
             voice_muffin_is_mouse_button_up(w_param) ||
             voice_muffin_is_mouse_wheel(w_param))) {
            const MSLLHOOKSTRUCT *event = (const MSLLHOOKSTRUCT *)l_param;
            if (event != NULL && event->dwExtraInfo != payload->marker) {
                if (voice_muffin_is_mouse_button_down(w_param)) {
                    voice_muffin_record_pointer(payload, 1,
                        voice_muffin_mouse_button(w_param),
                        event->time, event->pt.x, event->pt.y);
                }
                else if (voice_muffin_is_mouse_button_up(w_param)) {
                    voice_muffin_record_pointer(payload, 2,
                        voice_muffin_mouse_button(w_param),
                        event->time, event->pt.x, event->pt.y);
                }
                else {
                    voice_muffin_record_pointer(payload, 3, 0,
                        event->time, event->pt.x, event->pt.y);
                }
            }
        }
    }
    return call_next(n_code, w_param, l_param);
}


LRESULT CALLBACK
voice_muffin_keyboard_hook(int n_code, WPARAM w_param, LPARAM l_param)
{
    return voice_muffin_keyboard_callback_core(
        n_code,
        w_param,
        l_param,
        voice_muffin_call_next_windows
    );
}


LRESULT CALLBACK
voice_muffin_mouse_hook(int n_code, WPARAM w_param, LPARAM l_param)
{
    return voice_muffin_mouse_callback_core(
        n_code,
        w_param,
        l_param,
        voice_muffin_call_next_windows
    );
}


void CALLBACK
voice_muffin_foreground_hook(
    HWINEVENTHOOK hook,
    DWORD event,
    HWND window,
    LONG object_id,
    LONG child_id,
    DWORD event_thread,
    DWORD event_time
)
{
    VoiceMuffinHookPayload *payload;

    (void)hook;
    (void)event;
    (void)window;
    (void)object_id;
    (void)child_id;
    (void)event_thread;
    (void)event_time;

    payload = voice_muffin_get_active_payload();
    if (payload != NULL && payload->context_enabled) {
        voice_muffin_record(&payload->foreground_count, payload);
    }
}


void
voice_muffin_test_emit(
    VoiceMuffinHookPayload *payload,
    int event_kind,
    ULONG_PTR marker
)
{
    if (payload == NULL) {
        return;
    }

    switch (event_kind) {
        case VOICE_MUFFIN_TEST_FOREGROUND:
            voice_muffin_record(&payload->foreground_count, payload);
            break;
        case VOICE_MUFFIN_TEST_KEY_DOWN:
            if (marker != payload->marker) {
                voice_muffin_record(&payload->keyboard_count, payload);
            }
            break;
        case VOICE_MUFFIN_TEST_MOUSE_BUTTON_DOWN:
            if (marker != payload->marker) {
                voice_muffin_record_pointer(payload, 1, 1, GetTickCount(), 0, 0);
            }
            break;
        case VOICE_MUFFIN_TEST_MOUSE_WHEEL:
            if (marker != payload->marker) {
                voice_muffin_record_pointer(payload, 3, 0, GetTickCount(), 0, 0);
            }
            break;
        case VOICE_MUFFIN_TEST_MOUSE_BUTTON_UP:
            if (marker != payload->marker) {
                voice_muffin_record_pointer(payload, 2, 1, GetTickCount(), 0, 0);
            }
            break;
        case VOICE_MUFFIN_TEST_KEY_UP:
        case VOICE_MUFFIN_TEST_MOUSE_MOVE:
        case VOICE_MUFFIN_TEST_MOUSE_DRAG:
        default:
            break;
    }
}

void
voice_muffin_test_emit_pointer(
    VoiceMuffinHookPayload *payload, int kind, int button,
    DWORD timestamp_ms, LONG x, LONG y, ULONG_PTR marker
)
{
    if (payload != NULL && marker != payload->marker &&
        kind >= 1 && kind <= 3 && button >= 0 && button <= 4) {
        voice_muffin_record_pointer(payload, (DWORD)kind, (DWORD)button,
                                    timestamp_ms, x, y);
    }
}
