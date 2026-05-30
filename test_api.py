"""Quick API test script for PneumoScan endpoints — stdlib only."""
import urllib.request
import urllib.error
import json
import os
import http.cookiejar

BASE = "http://127.0.0.1:5001"

# Cookie-aware opener
cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

def api(method, path, json_data=None, file_path=None, form_data=None):
    url = BASE + path
    headers = {}
    body = None
    
    if json_data:
        body = json.dumps(json_data).encode()
        headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
    elif file_path:
        boundary = "----PneumoTestBoundary"
        parts = []
        with open(file_path, "rb") as f:
            file_data = f.read()
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.png\"\r\nContent-Type: image/png\r\n\r\n".encode() + file_data + b"\r\n")
        if form_data:
            for k, v in form_data.items():
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
    else:
        req = urllib.request.Request(url, method=method)
    
    try:
        resp = opener.open(req)
        ct = resp.headers.get("Content-Type", "")
        if "json" in ct:
            return resp.status, json.loads(resp.read())
        else:
            data = resp.read()
            return resp.status, f"[binary: {len(data)} bytes, type={ct}]"
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

print("=" * 60)
print("PneumoScan AI — API Tests")
print("=" * 60)

# 1
print("\n1. Health Check")
s, d = api("GET", "/health")
print(f"   {s}: {d}")

# 2
print("\n2. Samples List")
s, d = api("GET", "/samples")
print(f"   {s}: {len(d.get('samples',[]))} samples found")

# 3
print("\n3. Register User")
s, d = api("POST", "/auth/register", json_data={"name":"Dr. Demo","email":"demo@test.com","password":"demo123"})
print(f"   {s}: {d}")

# 4
print("\n4. Auth Check (should be logged in)")
s, d = api("GET", "/auth/me")
print(f"   {s}: {d}")

# 5
print("\n5. Predict (authenticated, with heatmap)")
s, d = api("POST", "/predict", file_path="test_xray.png", form_data={"threshold":"medical"})
if isinstance(d, dict):
    hm = d.pop("heatmap", "")
    print(f"   {s}: label={d.get('label')}, conf={d.get('confidence')}, heatmap={len(hm)} chars, pred_id={d.get('prediction_id')}")
    pred_id = d.get("prediction_id")
else:
    print(f"   {s}: {d}")
    pred_id = None

# 6
print("\n6. History")
s, d = api("GET", "/history")
print(f"   {s}: {len(d.get('predictions',[]))} predictions")

# 7
if pred_id:
    print(f"\n7. PDF Report (id={pred_id})")
    s, d = api("GET", f"/report/{pred_id}")
    print(f"   {s}: {d}")
else:
    print("\n7. PDF Report — SKIPPED (no prediction_id)")

# 8
print("\n8. Logout")
s, d = api("POST", "/auth/logout")
print(f"   {s}: {d}")

# 9
print("\n9. Auth Check (should be logged out)")
s, d = api("GET", "/auth/me")
print(f"   {s}: {d}")

# 10
print("\n10. Login")
s, d = api("POST", "/auth/login", json_data={"email":"demo@test.com","password":"demo123"})
print(f"   {s}: {d}")

print("\n" + "=" * 60)
print("All tests complete!")
print("=" * 60)
