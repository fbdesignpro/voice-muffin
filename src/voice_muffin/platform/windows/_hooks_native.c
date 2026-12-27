/* SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro) */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdint.h>

#include "_hooks_callbacks.h"


#define READY_OK 1
#define READY_TIMEOUT 2
#define READY_STOPPED 3
#define READY_FOREGROUND_HOOK_FAILED 4
#define READY_KEYBOARD_HOOK_FAILED 5
#define READY_MOUSE_HOOK_FAILED 6
#define READY_PUMP_EXITED 7

#define PUMP_STARTING 0
#define PUMP_READY 1
#define PUMP_STOP_REQUESTED 2
#define PUMP_FAILED 3
#define PUMP_EXITED 4

#define INSTALL_FOREGROUND 1
#define INSTALL_KEYBOARD 2
#define INSTALL_MOUSE 3
#define INSTALL_BEFORE_READY 4

#define TEST_CALL_NEXT_RESULT ((LRESULT)0x13579BDF)
#define WM_CONTEXT_MODE (WM_APP + 71)


typedef struct PumpHandleObject {
    PyObject_HEAD
    CRITICAL_SECTION lock;
    int lock_initialized;
    HANDLE stop_event;
    HANDLE ready_event;
    HANDLE exited_event;
    HANDLE test_release_event;
    HANDLE test_pause_reached_event;
    HANDLE context_event;
    HWINEVENTHOOK foreground_hook;
    HHOOK keyboard_hook;
    HHOOK mouse_hook;
    DWORD pump_thread_id;
    int state;
    int ready_status;
    int runner_claimed;
    int runner_live;
    int stop_signal_count;
    int test_fake_hooks;
    int test_failure_step;
    int test_pause_step;
    int keyboard_only;
    int requested_context;
    ULONG_PTR requested_marker;
    int context_status;
    VoiceMuffinHookPayload payload;
} PumpHandleObject;


static PyTypeObject *PumpHandleType = NULL;
static PyObject *PumpBusyError = NULL;
static SRWLOCK active_lock = SRWLOCK_INIT;
static PumpHandleObject *active_handle = NULL;
static volatile LONG64 next_source_id = 0;


static int
handle_stop_requested(PumpHandleObject *handle)
{
    return WaitForSingleObject(handle->stop_event, 0) == WAIT_OBJECT_0;
}


static void
publish_readiness_locked(PumpHandleObject *handle, int status)
{
    if (handle->ready_status == 0) {
        handle->ready_status = status;
        SetEvent(handle->ready_event);
    }
}


static int
release_active_reservation(PumpHandleObject *handle)
{
    int released = 0;

    AcquireSRWLockExclusive(&active_lock);
    if (active_handle == handle) {
        active_handle = NULL;
        released = 1;
    }
    ReleaseSRWLockExclusive(&active_lock);
    return released;
}


static int
reserve_active_handle(PumpHandleObject *handle)
{
    int reserved = 0;

    AcquireSRWLockExclusive(&active_lock);
    if (active_handle == NULL) {
        active_handle = handle;
        Py_INCREF(handle); /* Released only after this run reaches EXITED. */
        reserved = 1;
    }
    ReleaseSRWLockExclusive(&active_lock);
    return reserved;
}


static void
pump_handle_dealloc(PyObject *object)
{
    PumpHandleObject *handle = (PumpHandleObject *)object;

    if (handle->test_pause_reached_event != NULL) {
        CloseHandle(handle->test_pause_reached_event);
    }
    if (handle->context_event != NULL) CloseHandle(handle->context_event);
    if (handle->test_release_event != NULL) {
        CloseHandle(handle->test_release_event);
    }
    if (handle->exited_event != NULL) {
        CloseHandle(handle->exited_event);
    }
    if (handle->ready_event != NULL) {
        CloseHandle(handle->ready_event);
    }
    if (handle->stop_event != NULL) {
        CloseHandle(handle->stop_event);
    }
    if (handle->lock_initialized) {
        DeleteCriticalSection(&handle->lock);
    }
    Py_TYPE(object)->tp_free(object);
}


static PyType_Slot pump_handle_slots[] = {
    {Py_tp_dealloc, pump_handle_dealloc},
    {Py_tp_doc, "Opaque one-shot native hook-pump handle."},
    {0, NULL}
};


static PyType_Spec pump_handle_spec = {
    "voice_muffin.platform.windows._hooks_native.PumpHandle",
    sizeof(PumpHandleObject),
    0,
    Py_TPFLAGS_DEFAULT,
    pump_handle_slots
};


static PumpHandleObject *
require_handle(PyObject *object)
{
    if (PumpHandleType == NULL || !Py_IS_TYPE(object, PumpHandleType)) {
        PyErr_SetString(PyExc_TypeError, "expected a PumpHandle");
        return NULL;
    }
    return (PumpHandleObject *)object;
}


static int
parse_marker(PyObject *object, ULONG_PTR *marker)
{
    unsigned long long value = PyLong_AsUnsignedLongLong(object);
    if (value == (unsigned long long)-1 && PyErr_Occurred()) {
        return 0;
    }
    if (value == 0 || value > (unsigned long long)(ULONG_PTR)-1) {
        PyErr_SetString(PyExc_ValueError, "marker must be a nonzero pointer-sized integer");
        return 0;
    }
    *marker = (ULONG_PTR)value;
    return 1;
}


static int
parse_test_event_marker(PyObject *object, ULONG_PTR *marker)
{
    unsigned long long value = PyLong_AsUnsignedLongLong(object);
    if (value == (unsigned long long)-1 && PyErr_Occurred()) {
        return 0;
    }
    if (value > (unsigned long long)(ULONG_PTR)-1) {
        PyErr_SetString(PyExc_ValueError, "test marker must fit in a pointer-sized integer");
        return 0;
    }
    *marker = (ULONG_PTR)value;
    return 1;
}


static PumpHandleObject *
allocate_handle(ULONG_PTR marker, int fake_hooks, int failure_step, int pause_step)
{
    PumpHandleObject *handle;
    DWORD error;

    handle = (PumpHandleObject *)PumpHandleType->tp_alloc(PumpHandleType, 0);
    if (handle == NULL) {
        return NULL;
    }

    handle->lock_initialized = 0;
    handle->stop_event = NULL;
    handle->ready_event = NULL;
    handle->exited_event = NULL;
    handle->test_release_event = NULL;
    handle->test_pause_reached_event = NULL;
    handle->foreground_hook = NULL;
    handle->keyboard_hook = NULL;
    handle->mouse_hook = NULL;
    handle->pump_thread_id = 0;
    handle->state = PUMP_STARTING;
    handle->ready_status = 0;
    handle->runner_claimed = 0;
    handle->runner_live = 0;
    handle->stop_signal_count = 0;
    handle->test_fake_hooks = fake_hooks;
    handle->test_failure_step = failure_step;
    handle->test_pause_step = pause_step;
    ZeroMemory(&handle->payload, sizeof(handle->payload));
    handle->payload.marker = marker;
    handle->payload.context_enabled = 1;
    handle->payload.source_id = InterlockedIncrement64(&next_source_id);

    InitializeCriticalSection(&handle->lock);
    handle->lock_initialized = 1;
    handle->stop_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    handle->ready_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    handle->exited_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    handle->test_release_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    handle->test_pause_reached_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    handle->context_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (handle->stop_event == NULL ||
        handle->ready_event == NULL ||
        handle->exited_event == NULL ||
        handle->test_release_event == NULL ||
        handle->test_pause_reached_event == NULL || handle->context_event == NULL) {
        error = GetLastError();
        Py_DECREF(handle);
        PyErr_SetFromWindowsErr((int)error);
        return NULL;
    }

    if (!reserve_active_handle(handle)) {
        Py_DECREF(handle);
        PyErr_SetString(PumpBusyError, "a native hook pump is already active");
        return NULL;
    }
    return handle;
}


static PyObject *
hooks_native_create_pump(PyObject *Py_UNUSED(module), PyObject *marker_object)
{
    ULONG_PTR marker;
    PumpHandleObject *handle;

    if (!parse_marker(marker_object, &marker)) {
        return NULL;
    }
    handle = allocate_handle(marker, 0, 0, 0);
    return (PyObject *)handle;
}


static PyObject *
hooks_native_create_stats_pump(PyObject *Py_UNUSED(module), PyObject *marker_object)
{
    ULONG_PTR marker;
    PumpHandleObject *handle;
    if (!parse_marker(marker_object, &marker)) return NULL;
    handle = allocate_handle(marker, 0, 0, 0);
    if (handle == NULL) return NULL;
    handle->keyboard_only = 1;
    handle->payload.context_enabled = 0;
    handle->payload.physical_enabled = 1;
    return (PyObject *)handle;
}


static PyObject *
hooks_native_test_create_pump(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *marker_object;
    ULONG_PTR marker;
    int failure_step = 0;
    int pause_step = 0;
    PumpHandleObject *handle;

    if (!PyArg_ParseTuple(
            args,
            "O|ii:_test_create_pump",
            &marker_object,
            &failure_step,
            &pause_step)) {
        return NULL;
    }
    if (!parse_marker(marker_object, &marker)) {
        return NULL;
    }
    if (failure_step < 0 || failure_step > INSTALL_MOUSE) {
        PyErr_SetString(PyExc_ValueError, "failure_step must be between 0 and 3");
        return NULL;
    }
    if (pause_step < 0 || pause_step > INSTALL_BEFORE_READY) {
        PyErr_SetString(PyExc_ValueError, "pause_step must be between 0 and 4");
        return NULL;
    }
    handle = allocate_handle(marker, 1, failure_step, pause_step);
    return (PyObject *)handle;
}


static int
pause_for_test(PumpHandleObject *handle, int step)
{
    HANDLE events[2];
    DWORD wait_result;

    if (handle->test_pause_step != step) {
        return !handle_stop_requested(handle);
    }

    SetEvent(handle->test_pause_reached_event);
    events[0] = handle->stop_event;
    events[1] = handle->test_release_event;
    wait_result = WaitForMultipleObjects(2, events, FALSE, INFINITE);
    return wait_result == WAIT_OBJECT_0 + 1 && !handle_stop_requested(handle);
}


static int
install_foreground_hook(PumpHandleObject *handle)
{
    if (handle->test_failure_step == INSTALL_FOREGROUND) {
        return 0;
    }
    if (handle->test_fake_hooks) {
        handle->foreground_hook = (HWINEVENTHOOK)(ULONG_PTR)1;
        return 1;
    }
    handle->foreground_hook = SetWinEventHook(
        EVENT_SYSTEM_FOREGROUND,
        EVENT_SYSTEM_FOREGROUND,
        NULL,
        voice_muffin_foreground_hook,
        0,
        0,
        WINEVENT_OUTOFCONTEXT
    );
    return handle->foreground_hook != NULL;
}


static HMODULE
callback_module_handle(void)
{
    HMODULE module = NULL;
    GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        (LPCWSTR)(const void *)voice_muffin_keyboard_hook,
        &module
    );
    return module;
}


static int
install_keyboard_hook(PumpHandleObject *handle)
{
    HMODULE module;

    if (handle->test_failure_step == INSTALL_KEYBOARD) {
        return 0;
    }
    if (handle->test_fake_hooks) {
        handle->keyboard_hook = (HHOOK)(ULONG_PTR)1;
        return 1;
    }
    module = callback_module_handle();
    if (module == NULL) {
        return 0;
    }
    handle->keyboard_hook = SetWindowsHookExW(
        WH_KEYBOARD_LL,
        voice_muffin_keyboard_hook,
        module,
        0
    );
    return handle->keyboard_hook != NULL;
}


static int
install_mouse_hook(PumpHandleObject *handle)
{
    HMODULE module;

    if (handle->test_failure_step == INSTALL_MOUSE) {
        return 0;
    }
    if (handle->test_fake_hooks) {
        handle->mouse_hook = (HHOOK)(ULONG_PTR)1;
        return 1;
    }
    module = callback_module_handle();
    if (module == NULL) {
        return 0;
    }
    handle->mouse_hook = SetWindowsHookExW(
        WH_MOUSE_LL,
        voice_muffin_mouse_hook,
        module,
        0
    );
    return handle->mouse_hook != NULL;
}


static void
remove_installed_hooks(PumpHandleObject *handle)
{
    if (handle->mouse_hook != NULL) {
        if (!handle->test_fake_hooks) {
            UnhookWindowsHookEx(handle->mouse_hook);
        }
        handle->mouse_hook = NULL;
    }
    if (handle->keyboard_hook != NULL) {
        if (!handle->test_fake_hooks) {
            UnhookWindowsHookEx(handle->keyboard_hook);
        }
        handle->keyboard_hook = NULL;
    }
    if (handle->foreground_hook != NULL) {
        if (!handle->test_fake_hooks) {
            UnhookWinEvent(handle->foreground_hook);
        }
        handle->foreground_hook = NULL;
    }
}


static int
publish_ready(PumpHandleObject *handle)
{
    int published = 0;

    EnterCriticalSection(&handle->lock);
    if (handle->state == PUMP_STARTING && !handle_stop_requested(handle)) {
        handle->state = PUMP_READY;
        publish_readiness_locked(handle, READY_OK);
        published = 1;
    }
    LeaveCriticalSection(&handle->lock);
    return published;
}


/* Install and remove session-only channels on their owning Windows thread. */
static void
apply_context_mode(PumpHandleObject *handle)
{
    int enabled;
    EnterCriticalSection(&handle->lock);
    enabled = handle->requested_context;
    handle->payload.context_enabled = 0;
    if (handle->mouse_hook != NULL) {
        if (!handle->test_fake_hooks) UnhookWindowsHookEx(handle->mouse_hook);
        handle->mouse_hook = NULL;
    }
    if (handle->foreground_hook != NULL) {
        if (!handle->test_fake_hooks) UnhookWinEvent(handle->foreground_hook);
        handle->foreground_hook = NULL;
    }
    handle->context_status = READY_OK;
    if (enabled) {
        handle->payload.marker = handle->requested_marker;
        if (!install_foreground_hook(handle)) {
            handle->context_status = READY_FOREGROUND_HOOK_FAILED;
        }
        else if (!install_mouse_hook(handle)) {
            if (!handle->test_fake_hooks) UnhookWinEvent(handle->foreground_hook);
            handle->foreground_hook = NULL;
            handle->context_status = READY_MOUSE_HOOK_FAILED;
        }
        else {
            handle->payload.context_enabled = 1;
        }
    }
    SetEvent(handle->context_event);
    LeaveCriticalSection(&handle->lock);
}


static int
run_message_pump(PumpHandleObject *handle)
{
    HANDLE stop_event = handle->stop_event;
    MSG message;

    for (;;) {
        DWORD wait_result = MsgWaitForMultipleObjectsEx(
            1,
            &stop_event,
            INFINITE,
            QS_ALLINPUT,
            MWMO_INPUTAVAILABLE
        );
        if (wait_result == WAIT_OBJECT_0) {
            return READY_STOPPED;
        }
        if (wait_result == WAIT_OBJECT_0 + 1) {
            while (PeekMessageW(&message, NULL, 0, 0, PM_REMOVE)) {
                if (message.message == WM_QUIT) {
                    return READY_PUMP_EXITED;
                }
                if (message.message == WM_CONTEXT_MODE) {
                    apply_context_mode(handle);
                    continue;
                }
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            continue;
        }
        return READY_PUMP_EXITED;
    }
}


static int
pump_main(PumpHandleObject *handle)
{
    int terminal_status = READY_PUMP_EXITED;
    int released;
    MSG message;

    handle->pump_thread_id = GetCurrentThreadId();

    if (handle_stop_requested(handle)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }

    /* Force creation of the runner's queue, but never use it as the stop latch. */
    PeekMessageW(&message, NULL, WM_USER, WM_USER, PM_NOREMOVE);
    voice_muffin_activate_payload(&handle->payload);

    if (!pause_for_test(handle, INSTALL_FOREGROUND)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }
    if (!handle->keyboard_only && !install_foreground_hook(handle)) {
        terminal_status = handle_stop_requested(handle)
            ? READY_STOPPED
            : READY_FOREGROUND_HOOK_FAILED;
        goto cleanup;
    }
    if (handle_stop_requested(handle)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }

    if (!pause_for_test(handle, INSTALL_KEYBOARD)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }
    if (!install_keyboard_hook(handle)) {
        terminal_status = handle_stop_requested(handle)
            ? READY_STOPPED
            : READY_KEYBOARD_HOOK_FAILED;
        goto cleanup;
    }
    if (handle_stop_requested(handle)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }

    if (!pause_for_test(handle, INSTALL_MOUSE)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }
    if (!handle->keyboard_only && !install_mouse_hook(handle)) {
        terminal_status = handle_stop_requested(handle)
            ? READY_STOPPED
            : READY_MOUSE_HOOK_FAILED;
        goto cleanup;
    }
    if (handle_stop_requested(handle)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }

    if (!pause_for_test(handle, INSTALL_BEFORE_READY)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }
    if (!publish_ready(handle)) {
        terminal_status = READY_STOPPED;
        goto cleanup;
    }

    terminal_status = run_message_pump(handle);

cleanup:
    remove_installed_hooks(handle);
    voice_muffin_deactivate_payload(&handle->payload);

    EnterCriticalSection(&handle->lock);
    if (handle->ready_status == 0) {
        if (terminal_status != READY_STOPPED) {
            handle->state = PUMP_FAILED;
        }
        publish_readiness_locked(handle, terminal_status);
    }
    handle->runner_live = 0;
    handle->state = PUMP_EXITED;
    SetEvent(handle->exited_event);
    LeaveCriticalSection(&handle->lock);

    released = release_active_reservation(handle);
    return released;
}


static PyObject *
hooks_native_run_pump(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    int released = 0;

    if (handle == NULL) {
        return NULL;
    }

    EnterCriticalSection(&handle->lock);
    if (handle->runner_claimed) {
        LeaveCriticalSection(&handle->lock);
        PyErr_SetString(PyExc_RuntimeError, "PumpHandle may be run only once");
        return NULL;
    }
    handle->runner_claimed = 1;
    if (handle->state == PUMP_EXITED) {
        LeaveCriticalSection(&handle->lock);
        Py_RETURN_NONE;
    }
    handle->runner_live = 1;
    LeaveCriticalSection(&handle->lock);

    Py_BEGIN_ALLOW_THREADS
    released = pump_main(handle);
    Py_END_ALLOW_THREADS

    if (released) {
        Py_DECREF(handle); /* Drop the active-run reservation with the GIL held. */
    }
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_wait_ready(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *handle_object;
    PumpHandleObject *handle;
    int timeout_ms;
    DWORD wait_result;
    DWORD error = ERROR_SUCCESS;
    int status;

    if (!PyArg_ParseTuple(args, "Oi:wait_ready", &handle_object, &timeout_ms)) {
        return NULL;
    }
    handle = require_handle(handle_object);
    if (handle == NULL) {
        return NULL;
    }
    if (timeout_ms < 0) {
        PyErr_SetString(PyExc_ValueError, "timeout_ms must be non-negative");
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
    wait_result = WaitForSingleObject(handle->ready_event, (DWORD)timeout_ms);
    if (wait_result == WAIT_FAILED) {
        error = GetLastError();
    }
    Py_END_ALLOW_THREADS

    if (wait_result == WAIT_TIMEOUT) {
        return PyLong_FromLong(READY_TIMEOUT);
    }
    if (wait_result == WAIT_FAILED) {
        return PyErr_SetFromWindowsErr((int)error);
    }
    if (wait_result != WAIT_OBJECT_0) {
        PyErr_SetString(PyExc_RuntimeError, "unexpected native readiness wait result");
        return NULL;
    }

    EnterCriticalSection(&handle->lock);
    status = handle->ready_status;
    LeaveCriticalSection(&handle->lock);
    if (status == 0) {
        PyErr_SetString(PyExc_RuntimeError, "readiness event signaled without a status");
        return NULL;
    }
    return PyLong_FromLong(status);
}


static PyObject *
hooks_native_stop(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    int unclaimed_exit = 0;
    int released;

    if (handle == NULL) {
        return NULL;
    }

    EnterCriticalSection(&handle->lock);
    if (handle->state != PUMP_EXITED) {
        if (handle->stop_signal_count == 0) {
            handle->stop_signal_count = 1;
            SetEvent(handle->stop_event);
        }
        if (!handle->runner_claimed) {
            handle->state = PUMP_STOP_REQUESTED;
            publish_readiness_locked(handle, READY_STOPPED);
            handle->state = PUMP_EXITED;
            SetEvent(handle->exited_event);
            unclaimed_exit = 1;
        }
        else if (handle->state != PUMP_FAILED) {
            handle->state = PUMP_STOP_REQUESTED;
        }
    }
    LeaveCriticalSection(&handle->lock);

    if (unclaimed_exit) {
        voice_muffin_deactivate_payload(&handle->payload);
        released = release_active_reservation(handle);
        if (released) {
            Py_DECREF(handle);
        }
    }
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_is_running(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    int running;

    if (handle == NULL) {
        return NULL;
    }
    EnterCriticalSection(&handle->lock);
    running = handle->state == PUMP_READY &&
              handle->runner_live &&
              !handle_stop_requested(handle);
    LeaveCriticalSection(&handle->lock);
    return PyBool_FromLong(running);
}


static LONG64
read_counter(volatile LONG64 *counter)
{
    return InterlockedCompareExchange64(counter, 0, 0);
}


static PyObject *
hooks_native_generation(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    LONG64 generation;

    if (handle == NULL) {
        return NULL;
    }
    generation = read_counter(&handle->payload.generation);
    return PyLong_FromLongLong(generation);
}


static PyObject *
hooks_native_counts(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);

    if (handle == NULL) {
        return NULL;
    }
    return Py_BuildValue(
        "{s:L,s:L,s:L,s:L}",
        "foreground",
        read_counter(&handle->payload.foreground_count),
        "keyboard",
        read_counter(&handle->payload.keyboard_count),
        "mouse_button",
        read_counter(&handle->payload.mouse_button_count),
        "mouse_wheel",
        read_counter(&handle->payload.mouse_wheel_count)
    );
}


static PyObject *
hooks_native_set_context(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *object, *marker_object;
    PumpHandleObject *handle;
    ULONG_PTR marker;
    int enabled, status;
    DWORD waited;
    HANDLE events[2];
    if (!PyArg_ParseTuple(args, "OpO:set_context", &object, &enabled, &marker_object)) return NULL;
    handle = require_handle(object);
    if (handle == NULL || !parse_marker(marker_object, &marker)) return NULL;
    EnterCriticalSection(&handle->lock);
    if (!handle->runner_live || handle_stop_requested(handle)) {
        LeaveCriticalSection(&handle->lock);
        return PyLong_FromLong(READY_STOPPED);
    }
    handle->requested_context = enabled;
    handle->requested_marker = marker;
    ResetEvent(handle->context_event);
    if (!PostThreadMessageW(handle->pump_thread_id, WM_CONTEXT_MODE, 0, 0)) {
        LeaveCriticalSection(&handle->lock);
        return PyLong_FromLong(READY_STOPPED);
    }
    LeaveCriticalSection(&handle->lock);
    events[0] = handle->context_event;
    events[1] = handle->exited_event;
    Py_BEGIN_ALLOW_THREADS
    waited = WaitForMultipleObjects(2, events, FALSE, 1000);
    Py_END_ALLOW_THREADS
    EnterCriticalSection(&handle->lock);
    status = waited == WAIT_OBJECT_0 ? handle->context_status : READY_STOPPED;
    LeaveCriticalSection(&handle->lock);
    return PyLong_FromLong(status);
}


/* Consume counts in bounded batches; Python allocation never holds the input lock. */
static PyObject *
hooks_native_physical_snapshot(PyObject *Py_UNUSED(module), PyObject *object)
{
    PumpHandleObject *handle = require_handle(object);
    VoiceMuffinPhysicalDay days[VOICE_MUFFIN_PHYSICAL_DAY_CAPACITY];
    LONG64 overflow;
    PyObject *counts, *result;
    int index;
    if (handle == NULL) return NULL;
    AcquireSRWLockExclusive(&handle->payload.observation_lock);
    CopyMemory(days, handle->payload.physical_days, sizeof(days));
    ZeroMemory(handle->payload.physical_days, sizeof(days));
    overflow = handle->payload.physical_overflow;
    ReleaseSRWLockExclusive(&handle->payload.observation_lock);
    counts = PyDict_New();
    if (counts == NULL) return NULL;
    for (index = 0; index < VOICE_MUFFIN_PHYSICAL_DAY_CAPACITY; ++index) {
        if (days[index].count > 0) {
            DWORD day = days[index].day;
            PyObject *key = PyUnicode_FromFormat("%04u-%02u-%02u", day / 10000, (day / 100) % 100, day % 100);
            PyObject *value = PyLong_FromLongLong(days[index].count);
            if (key == NULL || value == NULL || PyDict_SetItem(counts, key, value) < 0) {
                Py_XDECREF(key); Py_XDECREF(value); Py_DECREF(counts);
                return NULL;
            }
            Py_DECREF(key); Py_DECREF(value);
        }
    }
    result = Py_BuildValue("{s:O,s:L}", "by_day", counts, "overflow", overflow);
    Py_DECREF(counts);
    return result;
}


static LRESULT test_call_next(int code, WPARAM w, LPARAM l);


/* Exercise the real classification path without injecting into the desktop. */
static PyObject *
hooks_native_test_keyboard_batch(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *object;
    PumpHandleObject *handle;
    int count, index, flags = 0, up = 0;
    unsigned long long marker = 0;
    KBDLLHOOKSTRUCT event = {0};
    if (!PyArg_ParseTuple(args, "Oi|iKi:_test_keyboard_batch", &object, &count, &flags, &marker, &up)) return NULL;
    handle = require_handle(object);
    if (handle == NULL) return NULL;
    if (count < 0) { PyErr_SetString(PyExc_ValueError, "count must be non-negative"); return NULL; }
    event.flags = flags;
    event.dwExtraInfo = (ULONG_PTR)marker;
    Py_BEGIN_ALLOW_THREADS
    for (index = 0; index < count; ++index) {
        voice_muffin_keyboard_callback_core(0, up ? WM_KEYUP : WM_KEYDOWN,
            (LPARAM)&event, test_call_next);
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_test_physical_day(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *object;
    PumpHandleObject *handle;
    unsigned long day;
    if (!PyArg_ParseTuple(args, "Ok:_test_physical_day", &object, &day)) return NULL;
    handle = require_handle(object);
    if (handle == NULL) return NULL;
    voice_muffin_record_physical(&handle->payload, 0, day);
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_pointer_snapshot(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    VoiceMuffinPointerEvent copied[VOICE_MUFFIN_POINTER_CAPACITY];
    VoiceMuffinHookPayload *payload;
    LONG64 sequence, overflow, source_id, foreground, keyboard, button, wheel;
    PyObject *events, *counts, *result;
    Py_ssize_t count, index;
    LONG64 first;

    if (handle == NULL) return NULL;
    payload = &handle->payload;
    AcquireSRWLockShared(&payload->observation_lock);
    sequence = payload->pointer_sequence;
    overflow = payload->pointer_overflow;
    source_id = payload->source_id;
    foreground = read_counter(&payload->foreground_count);
    keyboard = read_counter(&payload->keyboard_count);
    button = read_counter(&payload->mouse_button_count);
    wheel = read_counter(&payload->mouse_wheel_count);
    count = (Py_ssize_t)(sequence < VOICE_MUFFIN_POINTER_CAPACITY
                         ? sequence : VOICE_MUFFIN_POINTER_CAPACITY);
    first = sequence - count + 1;
    for (index = 0; index < count; ++index) {
        copied[index] = payload->pointer_events[
            (first + index - 1) % VOICE_MUFFIN_POINTER_CAPACITY
        ];
    }
    ReleaseSRWLockShared(&payload->observation_lock);

    events = PyTuple_New(count);
    if (events == NULL) return NULL;
    for (index = 0; index < count; ++index) {
        VoiceMuffinPointerEvent *entry = &copied[index];
        PyObject *item = Py_BuildValue("(LIIIii)", entry->sequence, entry->kind,
                                       entry->button, entry->timestamp_ms,
                                       entry->x, entry->y);
        if (item == NULL) {
            Py_DECREF(events);
            return NULL;
        }
        PyTuple_SET_ITEM(events, index, item);
    }
    counts = Py_BuildValue("{s:L,s:L,s:L,s:L}",
        "foreground", foreground, "keyboard", keyboard,
        "mouse_button", button, "mouse_wheel", wheel);
    if (counts == NULL) {
        Py_DECREF(events);
        return NULL;
    }
    result = Py_BuildValue("{s:L,s:L,s:L,s:O,s:O}",
        "source_id", source_id, "sequence", sequence,
        "overflow", overflow, "counts", counts, "events", events);
    Py_DECREF(counts);
    Py_DECREF(events);
    return result;
}


static PyObject *
hooks_native_test_emit(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *handle_object;
    PyObject *marker_object;
    PumpHandleObject *handle;
    ULONG_PTR marker;
    int event_kind;

    if (!PyArg_ParseTuple(
            args,
            "OiO:_test_emit",
            &handle_object,
            &event_kind,
            &marker_object)) {
        return NULL;
    }
    handle = require_handle(handle_object);
    if (handle == NULL || !parse_test_event_marker(marker_object, &marker)) {
        return NULL;
    }
    if (event_kind < VOICE_MUFFIN_TEST_FOREGROUND ||
        event_kind > VOICE_MUFFIN_TEST_MOUSE_BUTTON_UP) {
        PyErr_SetString(PyExc_ValueError, "unknown test event kind");
        return NULL;
    }

    EnterCriticalSection(&handle->lock);
    if (handle->state != PUMP_READY || !handle->runner_live) {
        LeaveCriticalSection(&handle->lock);
        PyErr_SetString(PyExc_RuntimeError, "test events require a running pump");
        return NULL;
    }
    voice_muffin_test_emit(&handle->payload, event_kind, marker);
    LeaveCriticalSection(&handle->lock);
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_test_emit_pointer(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *handle_object, *marker_object;
    PumpHandleObject *handle;
    ULONG_PTR marker;
    int kind, button, x, y;
    unsigned int timestamp;
    if (!PyArg_ParseTuple(args, "OiiIiiO:_test_emit_pointer",
                          &handle_object, &kind, &button, &timestamp,
                          &x, &y, &marker_object)) return NULL;
    handle = require_handle(handle_object);
    if (handle == NULL || !parse_test_event_marker(marker_object, &marker)) return NULL;
    if (kind < 1 || kind > 3 || button < 0 || button > 4) {
        PyErr_SetString(PyExc_ValueError, "invalid pointer event");
        return NULL;
    }
    EnterCriticalSection(&handle->lock);
    if (handle->state != PUMP_READY || !handle->runner_live) {
        LeaveCriticalSection(&handle->lock);
        PyErr_SetString(PyExc_RuntimeError, "test events require a running pump");
        return NULL;
    }
    voice_muffin_test_emit_pointer(&handle->payload, kind, button,
        (DWORD)timestamp, (LONG)x, (LONG)y, marker);
    LeaveCriticalSection(&handle->lock);
    Py_RETURN_NONE;
}


static LRESULT
test_call_next(int n_code, WPARAM w_param, LPARAM l_param)
{
    (void)n_code;
    (void)w_param;
    (void)l_param;
    return TEST_CALL_NEXT_RESULT;
}


static PyObject *
hooks_native_test_negative_keyboard(PyObject *Py_UNUSED(module), PyObject *pointer_object)
{
    unsigned long long pointer = PyLong_AsUnsignedLongLong(pointer_object);
    LRESULT result;

    if (pointer == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    result = voice_muffin_keyboard_callback_core(
        -1,
        WM_KEYDOWN,
        (LPARAM)(ULONG_PTR)pointer,
        test_call_next
    );
    return PyLong_FromLongLong((long long)result);
}


static PyObject *
hooks_native_test_negative_mouse(PyObject *Py_UNUSED(module), PyObject *pointer_object)
{
    unsigned long long pointer = PyLong_AsUnsignedLongLong(pointer_object);
    LRESULT result;

    if (pointer == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    result = voice_muffin_mouse_callback_core(
        -1,
        WM_LBUTTONDOWN,
        (LPARAM)(ULONG_PTR)pointer,
        test_call_next
    );
    return PyLong_FromLongLong((long long)result);
}


static PyObject *
hooks_native_test_wait_paused(PyObject *Py_UNUSED(module), PyObject *args)
{
    PyObject *handle_object;
    PumpHandleObject *handle;
    int timeout_ms;
    DWORD wait_result;

    if (!PyArg_ParseTuple(args, "Oi:_test_wait_paused", &handle_object, &timeout_ms)) {
        return NULL;
    }
    handle = require_handle(handle_object);
    if (handle == NULL) {
        return NULL;
    }
    if (timeout_ms < 0) {
        PyErr_SetString(PyExc_ValueError, "timeout_ms must be non-negative");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    wait_result = WaitForSingleObject(handle->test_pause_reached_event, (DWORD)timeout_ms);
    Py_END_ALLOW_THREADS
    return PyBool_FromLong(wait_result == WAIT_OBJECT_0);
}


static PyObject *
hooks_native_test_release(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    if (handle == NULL) {
        return NULL;
    }
    SetEvent(handle->test_release_event);
    Py_RETURN_NONE;
}


static PyObject *
hooks_native_test_installed_mask(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    int mask = 0;

    if (handle == NULL) {
        return NULL;
    }
    EnterCriticalSection(&handle->lock);
    if (handle->foreground_hook != NULL) {
        mask |= 1;
    }
    if (handle->keyboard_hook != NULL) {
        mask |= 2;
    }
    if (handle->mouse_hook != NULL) {
        mask |= 4;
    }
    LeaveCriticalSection(&handle->lock);
    return PyLong_FromLong(mask);
}


static PyObject *
hooks_native_test_stop_count(PyObject *Py_UNUSED(module), PyObject *handle_object)
{
    PumpHandleObject *handle = require_handle(handle_object);
    int count;

    if (handle == NULL) {
        return NULL;
    }
    EnterCriticalSection(&handle->lock);
    count = handle->stop_signal_count;
    LeaveCriticalSection(&handle->lock);
    return PyLong_FromLong(count);
}


PyDoc_STRVAR(create_pump_doc, "create_pump(marker: int) -> PumpHandle");
PyDoc_STRVAR(run_pump_doc, "run_pump(handle: PumpHandle) -> None");
PyDoc_STRVAR(wait_ready_doc, "wait_ready(handle: PumpHandle, timeout_ms: int) -> int");
PyDoc_STRVAR(stop_doc, "stop(handle: PumpHandle) -> None");
PyDoc_STRVAR(is_running_doc, "is_running(handle: PumpHandle) -> bool");
PyDoc_STRVAR(generation_doc, "generation(handle: PumpHandle) -> int");
PyDoc_STRVAR(counts_doc, "counts(handle: PumpHandle) -> dict[str, int]");
PyDoc_STRVAR(pointer_snapshot_doc, "pointer_snapshot(handle: PumpHandle) -> dict");


static PyMethodDef hooks_native_methods[] = {
    {"create_pump", hooks_native_create_pump, METH_O, create_pump_doc},
    {"create_stats_pump", hooks_native_create_stats_pump, METH_O, NULL},
    {"set_context", hooks_native_set_context, METH_VARARGS, NULL},
    {"physical_snapshot", hooks_native_physical_snapshot, METH_O, NULL},
    {"_test_keyboard_batch", hooks_native_test_keyboard_batch, METH_VARARGS, NULL},
    {"_test_physical_day", hooks_native_test_physical_day, METH_VARARGS, NULL},
    {"run_pump", hooks_native_run_pump, METH_O, run_pump_doc},
    {"wait_ready", hooks_native_wait_ready, METH_VARARGS, wait_ready_doc},
    {"stop", hooks_native_stop, METH_O, stop_doc},
    {"is_running", hooks_native_is_running, METH_O, is_running_doc},
    {"generation", hooks_native_generation, METH_O, generation_doc},
    {"counts", hooks_native_counts, METH_O, counts_doc},
    {"pointer_snapshot", hooks_native_pointer_snapshot, METH_O, pointer_snapshot_doc},
    {"_test_create_pump", hooks_native_test_create_pump, METH_VARARGS, NULL},
    {"_test_emit", hooks_native_test_emit, METH_VARARGS, NULL},
    {"_test_emit_pointer", hooks_native_test_emit_pointer, METH_VARARGS, NULL},
    {"_test_negative_keyboard", hooks_native_test_negative_keyboard, METH_O, NULL},
    {"_test_negative_mouse", hooks_native_test_negative_mouse, METH_O, NULL},
    {"_test_wait_paused", hooks_native_test_wait_paused, METH_VARARGS, NULL},
    {"_test_release", hooks_native_test_release, METH_O, NULL},
    {"_test_installed_mask", hooks_native_test_installed_mask, METH_O, NULL},
    {"_test_stop_count", hooks_native_test_stop_count, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};


static struct PyModuleDef hooks_native_module = {
    PyModuleDef_HEAD_INIT,
    "_hooks_native",
    "Windows native invalidation hook pump.",
    -1,
    hooks_native_methods,
    NULL,
    NULL,
    NULL,
    NULL
};


static int
add_int_constant(PyObject *module, const char *name, long value)
{
    return PyModule_AddIntConstant(module, name, value);
}


PyMODINIT_FUNC
PyInit__hooks_native(void)
{
    PyObject *module;
    PyObject *type_object;
    PyObject *busy_error;

    module = PyModule_Create(&hooks_native_module);
    if (module == NULL) {
        return NULL;
    }

    type_object = PyType_FromSpec(&pump_handle_spec);
    if (type_object == NULL) {
        Py_DECREF(module);
        return NULL;
    }
    PumpHandleType = (PyTypeObject *)type_object;
    if (PyModule_AddObject(module, "PumpHandle", type_object) < 0) {
        Py_DECREF(type_object);
        Py_DECREF(module);
        return NULL;
    }

    busy_error = PyErr_NewException(
        "voice_muffin.platform.windows._hooks_native.PumpBusyError",
        PyExc_RuntimeError,
        NULL
    );
    if (busy_error == NULL) {
        Py_DECREF(module);
        return NULL;
    }
    PumpBusyError = busy_error;
    if (PyModule_AddObject(module, "PumpBusyError", busy_error) < 0) {
        Py_DECREF(busy_error);
        Py_DECREF(module);
        return NULL;
    }

    if (add_int_constant(module, "READY_OK", READY_OK) < 0 ||
        add_int_constant(module, "READY_TIMEOUT", READY_TIMEOUT) < 0 ||
        add_int_constant(module, "READY_STOPPED", READY_STOPPED) < 0 ||
        add_int_constant(
            module,
            "READY_FOREGROUND_HOOK_FAILED",
            READY_FOREGROUND_HOOK_FAILED
        ) < 0 ||
        add_int_constant(
            module,
            "READY_KEYBOARD_HOOK_FAILED",
            READY_KEYBOARD_HOOK_FAILED
        ) < 0 ||
        add_int_constant(module, "READY_MOUSE_HOOK_FAILED", READY_MOUSE_HOOK_FAILED) < 0 ||
        add_int_constant(module, "READY_PUMP_EXITED", READY_PUMP_EXITED) < 0 ||
        add_int_constant(module, "_TEST_FOREGROUND", VOICE_MUFFIN_TEST_FOREGROUND) < 0 ||
        add_int_constant(module, "_TEST_KEY_DOWN", VOICE_MUFFIN_TEST_KEY_DOWN) < 0 ||
        add_int_constant(module, "_TEST_KEY_UP", VOICE_MUFFIN_TEST_KEY_UP) < 0 ||
        add_int_constant(
            module,
            "_TEST_MOUSE_BUTTON_DOWN",
            VOICE_MUFFIN_TEST_MOUSE_BUTTON_DOWN
        ) < 0 ||
        add_int_constant(module, "_TEST_MOUSE_WHEEL", VOICE_MUFFIN_TEST_MOUSE_WHEEL) < 0 ||
        add_int_constant(module, "_TEST_MOUSE_MOVE", VOICE_MUFFIN_TEST_MOUSE_MOVE) < 0 ||
        add_int_constant(module, "_TEST_MOUSE_DRAG", VOICE_MUFFIN_TEST_MOUSE_DRAG) < 0 ||
        add_int_constant(module, "_TEST_MOUSE_BUTTON_UP", VOICE_MUFFIN_TEST_MOUSE_BUTTON_UP) < 0 ||
        add_int_constant(module, "_TEST_CALL_NEXT_RESULT", (long)TEST_CALL_NEXT_RESULT) < 0) {
        Py_DECREF(module);
        return NULL;
    }

    return module;
}
