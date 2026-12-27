# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from PyInstaller.utils.hooks import copy_metadata

# Voice Muffin uses the maintained `webrtcvad-wheels` distribution, while its
# import remains `webrtcvad`; the upstream hook looks up the obsolete dist name.
datas = copy_metadata("webrtcvad-wheels")
