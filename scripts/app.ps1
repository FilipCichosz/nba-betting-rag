# Start the API (127.0.0.1:8000) in the background and the UI (127.0.0.1:8501) in this window.
# Needs Docker Desktop running. Stop with Ctrl+C here; the API window closes with Stop-Job.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
docker compose up -d --wait
$py = Join-Path $root ".venv\Scripts\python.exe"
$api = Start-Job -ScriptBlock {
    param($py, $root)
    Set-Location $root
    & $py -m uvicorn nbarag.api:app --host 127.0.0.1 --port 8000
} -ArgumentList $py, $root
try {
    & $py -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501 `
        --browser.gatherUsageStats false
} finally {
    Stop-Job $api; Remove-Job $api
}
