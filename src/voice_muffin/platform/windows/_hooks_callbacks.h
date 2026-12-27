/* SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro) */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef VOICE_MUFFIN_HOOKS_CALLBACKS_H
#define VOICE_MUFFIN_HOOKS_CALLBACKS_H

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

/*
 * This header and _hooks_callbacks.c deliberately have no CPython dependency.
 * The hook path sees only this fixed-size payload, whose lifetime is protected
 * by the native pump's process-wide active-run reservation.
 */
#define VOICE_MUFFIN_POINTER_CAPACITY 128
#define VOICE_MUFFIN_PHYSICAL_DAY_CAPACITY 64

typedef struct VoiceMuffinPhysicalDay {
    DWORD day; /* local YYYYMMDD */
    LONG64 count;
} VoiceMuffinPhysicalDay;

typedef struct VoiceMuffinPointerEvent {
    LONG64 sequence;
    DWORD kind; /* 1 down, 2 up, 3 wheel */
    DWORD button; /* 1 left, 2 right, 3 middle, 4 X, 0 wheel */
    DWORD timestamp_ms;
    LONG x;
    LONG y;
} VoiceMuffinPointerEvent;

typedef struct DECLSPEC_ALIGN(8) VoiceMuffinHookPayload {
    ULONG_PTR marker;
    LONG64 source_id;
    SRWLOCK observation_lock;
    volatile LONG64 generation;
    volatile LONG64 foreground_count;
    volatile LONG64 keyboard_count;
    volatile LONG64 mouse_button_count;
    volatile LONG64 mouse_wheel_count;
    LONG64 pointer_sequence;
    LONG64 pointer_overflow;
    VoiceMuffinPointerEvent pointer_events[VOICE_MUFFIN_POINTER_CAPACITY];
    volatile LONG context_enabled;
    volatile LONG physical_enabled;
    LONG64 physical_overflow;
    VoiceMuffinPhysicalDay physical_days[VOICE_MUFFIN_PHYSICAL_DAY_CAPACITY];
} VoiceMuffinHookPayload;

typedef LRESULT (*VoiceMuffinCallNext)(int n_code, WPARAM w_param, LPARAM l_param);

enum VoiceMuffinTestEvent {
    VOICE_MUFFIN_TEST_FOREGROUND = 1,
    VOICE_MUFFIN_TEST_KEY_DOWN = 2,
    VOICE_MUFFIN_TEST_KEY_UP = 3,
    VOICE_MUFFIN_TEST_MOUSE_BUTTON_DOWN = 4,
    VOICE_MUFFIN_TEST_MOUSE_WHEEL = 5,
    VOICE_MUFFIN_TEST_MOUSE_MOVE = 6,
    VOICE_MUFFIN_TEST_MOUSE_DRAG = 7,
    VOICE_MUFFIN_TEST_MOUSE_BUTTON_UP = 8
};

void voice_muffin_activate_payload(VoiceMuffinHookPayload *payload);
void voice_muffin_deactivate_payload(VoiceMuffinHookPayload *payload);
void voice_muffin_record_physical(VoiceMuffinHookPayload *payload, DWORD flags, DWORD day);

LRESULT voice_muffin_keyboard_callback_core(
    int n_code,
    WPARAM w_param,
    LPARAM l_param,
    VoiceMuffinCallNext call_next
);
LRESULT voice_muffin_mouse_callback_core(
    int n_code,
    WPARAM w_param,
    LPARAM l_param,
    VoiceMuffinCallNext call_next
);

LRESULT CALLBACK voice_muffin_keyboard_hook(int n_code, WPARAM w_param, LPARAM l_param);
LRESULT CALLBACK voice_muffin_mouse_hook(int n_code, WPARAM w_param, LPARAM l_param);
void CALLBACK voice_muffin_foreground_hook(
    HWINEVENTHOOK hook,
    DWORD event,
    HWND window,
    LONG object_id,
    LONG child_id,
    DWORD event_thread,
    DWORD event_time
);

void voice_muffin_test_emit(
    VoiceMuffinHookPayload *payload,
    int event_kind,
    ULONG_PTR marker
);
void voice_muffin_test_emit_pointer(
    VoiceMuffinHookPayload *payload, int kind, int button,
    DWORD timestamp_ms, LONG x, LONG y, ULONG_PTR marker
);

#endif
