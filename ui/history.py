"""History tab: gallery, compare any two results, settings diff, restore settings."""
import pandas as pd
import streamlit as st

from core import history as hist
from ui.compare import render_compare
from ui.sidebar import apply_settings

COLS = 4


def _set(key, value):
    st.session_state[key] = value


def _delete(entry_id):
    hist.default().delete(entry_id)
    for k in ("hist_a", "hist_b"):
        if st.session_state.get(k) == entry_id:
            st.session_state.pop(k, None)


def _clear():
    hist.default().clear()
    st.session_state.pop("hist_a", None)
    st.session_state.pop("hist_b", None)


def _gallery(h, entries):
    for row_start in range(0, len(entries), COLS):
        cols = st.columns(COLS)
        for col, e in zip(cols, entries[row_start:row_start + COLS]):
            with col:
                st.image(str(h.thumb_path(e.id)), width="stretch")
                st.caption(e.label)
                b1, b2, b3, b4 = st.columns(4)
                b1.button("A", key=f"a_{e.id}", on_click=_set, args=("hist_a", e.id), help="Compare mein left (A)", width="stretch")
                b2.button("B", key=f"b_{e.id}", on_click=_set, args=("hist_b", e.id), help="Compare mein right (B)", width="stretch")
                b3.button("Set", key=f"s_{e.id}", on_click=apply_settings, args=(e.settings,),
                          help="Is result ki settings sidebar mein dobara lagao", width="stretch")
                b4.button("Del", key=f"d_{e.id}", on_click=_delete, args=(e.id,), help="Delete", width="stretch")


def render_history():
    h = hist.default()
    entries = h.entries()
    if not entries:
        st.info("Abhi koi result nahi. Single image tab mein koi image enhance karein, wo yahan khud save ho jayegi "
                f"(aakhri {h.max_items} results rakhi jati hain).")
        return

    by_id = {e.id: e for e in entries}
    ids = list(by_id)
    # defaults: B = newest, A = the one before it
    if st.session_state.get("hist_b") not in by_id:
        st.session_state["hist_b"] = ids[0]
    if st.session_state.get("hist_a") not in by_id:
        st.session_state["hist_a"] = ids[1] if len(ids) > 1 else ids[0]

    st.subheader("Compare")
    ca, cb = st.columns(2)
    ca.selectbox("A (left)", ids, key="hist_a", format_func=lambda i: by_id[i].label)
    cb.selectbox("B (right)", ids, key="hist_b", format_func=lambda i: by_id[i].label)
    a, b = by_id[st.session_state["hist_a"]], by_id[st.session_state["hist_b"]]

    if a.id == b.id:
        st.caption("A aur B same hain. Compare ke liye alag results chunein.")
    render_compare(h.load_image(a.id), h.load_image(b.id), left="A", right="B")

    rows = hist.diff(a, b)
    if rows and a.id != b.id:
        st.markdown("**Farq (A vs B)**")
        st.dataframe(pd.DataFrame(rows, columns=["Setting", "A", "B"]), hide_index=True, width="stretch")
    elif a.id != b.id:
        st.caption("Dono ki settings bilkul same hain.")

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("A download (PNG)", h.image_bytes(a.id), file_name=f"A_{a.id}.png", mime="image/png")
    d2.download_button("B download (PNG)", h.image_bytes(b.id), file_name=f"B_{b.id}.png", mime="image/png")
    d3.button("A ki settings lagao", on_click=apply_settings, args=(a.settings,))
    d4.button("B ki settings lagao", on_click=apply_settings, args=(b.settings,))

    st.divider()
    st.subheader(f"Saare results ({len(entries)})")
    _gallery(h, entries)

    st.divider()
    with st.expander("History saaf karein"):
        sure = st.checkbox("Haan, saari history delete karni hai", key="hist_clear_ok")
        st.button("Sab delete karein", on_click=_clear, disabled=not sure)
