# Repository Git Auto-Sync Rule

All modifications made in this repository must be automatically committed and pushed to `origin` (`main` branch) before completing the task:

1. Run `.\.venv\Scripts\python.exe -m pytest` when backend or test code changes.
2. Stage and commit changes (`git add .` and `git commit -m "<concise summary>"`).
3. Push to GitHub (`git push origin main`).
