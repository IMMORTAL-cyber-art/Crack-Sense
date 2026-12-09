# DEPLOYMENT CHECKLIST

## Included
- src/, webapp/, config/, assets/, requirements.txt, outputs/checkpoints/*.pth

## Excluded
- datasets/, external_validation/, .venv-gpu/, caches, logs, training artifacts

## Deployment folder size
- ~237.75 MB

## Import check
- `import webapp.app` succeeded in .venv-gpu.

## Unresolved blockers
- Grad-CAM requires optional classifier weights not bundled by default.
- Model files are large; use Git LFS or external hosting.
- Streamlit Community Cloud memory limits should be monitored.
PY