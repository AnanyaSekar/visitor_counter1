"""Streamlit Dashboard for Katomaran Visitor Counter Analytics."""
import json
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Visitor Counter Analytics Dashboard",
    page_icon="👥",
    layout="wide",
)

st.title("👥 Katomaran AI & Video Analytics - Visitor Counter Dashboard")
st.markdown("Real-time and post-run performance, visitor identification, and entry/exit analytics.")

out_dir_str = st.sidebar.text_input("Output Directory (`--out`)", value="out")
out_dir = Path(out_dir_str)

if not out_dir.exists():
    st.warning(f"Output directory '{out_dir}' does not exist yet. Run `python run.py` or `python eval.py` to generate results.")
    st.stop()

# 1. Load metrics and scorecard
metrics_file = out_dir / "metrics.json"
scorecard_file = out_dir / "scorecard.json"
db_file = out_dir / "visitors.db"
jsonl_file = out_dir / "events.jsonl"

col1, col2, col3, col4, col5 = st.columns(5)

visitors_count = 0
entries_count = 0
exits_count = 0

events = []
if jsonl_file.exists():
    for line in jsonl_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                events.append(json.loads(line))
            except Exception:
                pass

if events:
    entries_count = sum(1 for e in events if e.get("event") == "entry")
    exits_count = sum(1 for e in events if e.get("event") == "exit")
    visitors_count = len({e.get("face_id") for e in events})

metrics = {}
if metrics_file.exists():
    try:
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    except Exception:
        pass

col1.metric("Unique Visitors", visitors_count)
col2.metric("Total Entries", entries_count)
col3.metric("Total Exits", exits_count)
col4.metric("Throughput (FPS)", f"{metrics.get('fps', 'N/A')}")
col5.metric("Median Latency", f"{metrics.get('latency_ms_p50', 'N/A')} ms")

# Performance Scorecard section
st.subheader("⚡ Performance Scorecard")
if scorecard_file.exists():
    try:
        sc = json.loads(scorecard_file.read_text(encoding="utf-8"))["scorecard"]
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        pcol1.info(f"**Speed**: {sc['speed']['fps']} fps ({sc['speed']['x_real_time']}x Real-Time)")
        pcol2.info(f"**Latency**: p50: {sc['latency_ms']['p50']} ms | p95: {sc['latency_ms']['p95']} ms")
        pcol3.info(f"**CPU Load**: {sc['cpu']['cpu_s']}s ({sc['cpu']['avg_cores']} cores avg)")
        pcol4.info(f"**Memory**: {sc['memory_mb']['peak']} MB peak")
    except Exception as e:
        st.write(f"Could not parse scorecard: {e}")

# Events Table and Gallery
st.subheader("📋 Detected Events & Face Crops")
if events:
    tab1, tab2 = st.tabs(["Event Timeline", "Face Crops Gallery"])
    with tab1:
        df = pd.DataFrame(events)
        st.dataframe(df, use_container_width=True)

    with tab2:
        cols = st.columns(min(len(events), 6) or 1)
        for idx, ev in enumerate(events):
            crop_path = out_dir / ev.get("crop", "")
            col_idx = idx % len(cols)
            if crop_path.exists():
                caption = f"Face {ev.get('face_id')} - {ev.get('event').upper()} at {ev.get('video_time_s')}s"
                cols[col_idx].image(str(crop_path), caption=caption, use_container_width=True)
else:
    st.info("No events logged yet in `events.jsonl`.")

st.markdown("---")
st.caption("This project is a part of a hackathon run by https://katomaran.com")
