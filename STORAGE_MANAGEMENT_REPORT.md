# Storage Management Report

## Current storage
- Uploaded images and masks saved under MonitoringStore base_dir (outputs/monitoring by default).
- Generated PDFs saved under REPORT_OUTPUT_DIR (outputs/reports).
- Inspection records stored in monitoring_db.json.
- Files persist after refresh/restart on local disk; on Streamlit Cloud disk is ephemeral.
- Shared single store meant visitors could see same records.

## Changes
- get_monitoring_store now returns a session-scoped MonitoringStore in st.session_state using a per-session temp directory.
- Each visitor gets isolated inspection records.
- Temporary files remain in OS temp and are not committed to repo.
- PDF generation/download preserved.
- Existing tests pass (main copy).

## Cleanup
- Session temp dirs are not auto-deleted on server but are OS-managed; no permanent repo storage.
