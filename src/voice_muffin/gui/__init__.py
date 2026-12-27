# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Graphical application support for Voice Muffin.

The view owns one inbound message queue and drains it from one Tk ``after()``
pump. Tk and customtkinter widgets are touched only on the Tk main thread;
bootstrap, session, event-forwarder, hotkey, and tray threads may only enqueue
view messages and call explicitly thread-safe runtime APIs.
"""
