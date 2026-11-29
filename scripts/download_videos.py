import sys
import os
import urllib.request
import re

VIDEOS = {
    "record_20250620_190324.mp4": "1VSQVVWQkAwas6044lITJrB8jd3lUfFFy",
    "video_sample1.mp4": "1TtOql2_OaFdsrcxwFuxQKQrlq2huXcGL",
    "record_20250620_191230.mp4": "15mCUxmyaeKwYr-BVluty9_oBJq6mcd-Y",
    "record_20250620_191029.mp4": "1uKL2rDj_SAmyV5Dc16ePBitpF6zDKyNW",
    "record_20250620_185210.mp4": "1yb0DG8VRklSWmBUDjcAI25iMSJJieb5m",
}

def download_file_from_google_drive(id, destination):
    URL = "https://docs.google.com/uc?export=download&confirm=t"
    session = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    response = session.open(f"{URL}&id={id}")
    content = response.read()
    
    # Check for virus scan confirmation page
    if b"Google Drive - Virus scan warning" in content or b"download_warning" in content:
        # Extract confirm token
        html = content.decode('utf-8', errors='ignore')
        m = re.search(r'confirm=([^&"\']+)', html)
        token = m.group(1) if m else "t"
        response = session.open(f"{URL}&id={id}&confirm={token}")
        content = response.read()
        
    with open(destination, "wb") as f:
        f.write(content)
    print(f"Downloaded {destination} ({len(content)} bytes)")

from pathlib import Path

out_dir = Path(__file__).resolve().parents[1] / "data"
out_dir.mkdir(parents=True, exist_ok=True)

for name, fid in VIDEOS.items():
    dest = out_dir / name
    if not dest.exists() or dest.stat().st_size < 10000:
        print(f"Downloading {name}...")
        try:
            download_file_from_google_drive(fid, str(dest))
        except Exception as e:
            print(f"Failed {name}: {e}")
