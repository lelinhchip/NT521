"""Open Minato's local demo after the Streamlit server is ready."""
from pathlib import Path
import http.client
import subprocess
import sys
import time
import webbrowser

HOST = "127.0.0.1"
PORT = 8521
URL = f"http://{HOST}:{PORT}/"
ROOT = Path(__file__).resolve().parents[1]

def ready():
    c = http.client.HTTPConnection(HOST, PORT, timeout=1)
    try:
        c.request("GET","/_stcore/health")
        r = c.getresponse()
        return r.status == 200 and r.read(8) == b"ok"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()

def launch():
    if ready():
        print("APPT is already running at", URL)
        webbrowser.open(URL)
        return 0
    print("APPT - keep this window open. Press Ctrl+C to stop.",flush=True)
    cmd = [sys.executable,"-m","streamlit","run","demo_streamlit/app.py",
           "--server.address="+HOST,"--server.port="+str(PORT),"--server.headless=true",
           "--server.fileWatcherType=none","--browser.gatherUsageStats=false",
           "--browser.serverAddress="+HOST,"--theme.base=light","--theme.primaryColor=#087866",
           "--theme.backgroundColor=#f8fafb","--theme.secondaryBackgroundColor=#edf2f5",
           "--theme.textColor=#122d42"]
    server = subprocess.Popen(cmd,cwd=ROOT)
    try:
        for _ in range(120):
            if server.poll() is not None:
                return server.returncode
            if ready():
                print("Ready:", URL,flush=True)
                webbrowser.open(URL)
                break
            time.sleep(.5)
        else:
            print("Server is still starting. Open",URL,"when ready.",flush=True)
        return server.wait()
    except KeyboardInterrupt:
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.terminate()
            server.wait()
        return 0

if __name__ == "__main__":
    sys.exit(launch())
