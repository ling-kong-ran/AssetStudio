"""Finished assets: everything the product hands out ready-made, free or paid, whatever kind it is.

One place answers for all of them, so a workshop never asks the cloud, reads a price or unlocks anything itself:

    library.py       the list every screen, tool and export reads, and the kinds of asset there are (FAMILIES)
    api.py           /production/presets: list, state, download, thumbnail, unlock
    store.py         what may be used now, and its bytes: bundled files, or the cloud's, downloaded and decrypted in memory
    paid_export.py   the one gate every export passes
    asset_checks.py  what an asset has to pass before it is published
    licence_mark.py, crypto.py
    bundled/         the free ones that ship with the app, <family>/<slug>/: meta.json, thumb.png, and the content, which is
                     one payload.* or, for a skill, its chapters (store.bundled_files). An effect also has gas/, the
                     recordings of its simulated gas, so that it shows without a graphics card

A new kind of asset is a line in `library.FAMILIES` and a function `own_fields(entry)` where its workshop lives, for the
fields that no other kind has. Who may use it, what it costs and whether it is here is the same for every kind.
"""
