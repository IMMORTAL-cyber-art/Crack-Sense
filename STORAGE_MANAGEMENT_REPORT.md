# Storage Management Report

## Two report-generation modes

### Mode 1 - Generate & Download (No Permanent Saving)
- PDF generated in memory and offered via download button.
- No uploaded image, mask, PDF or inspection record is retained on server.
- Uses session-scoped temp storage only during processing.

### Mode 2 - Save Inspection
- Explicit Save Inspection persists record in session-scoped MonitoringStore.
- Saved inspections are isolated per visitor (session store).
- Owner can download or delete their saved inspections.
- On free Streamlit Cloud, storage is ephemeral per session; not permanent across restarts.

## Privacy
- No shared public history.
- Session-scoped stores prevent cross-visitor access.
- No uploads committed to GitHub.

## Limitations
- True authenticated owner-specific persistence requires auth + external DB; not available in free deployment.
- Current approach uses ephemeral session storage.
