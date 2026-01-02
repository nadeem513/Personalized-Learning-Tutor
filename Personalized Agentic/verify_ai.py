import requests
import json

url = "http://localhost:8002/ask"
payload = {"question": "What is an AI Agent?"}
headers = {"Content-Type": "application/json"}

try:
    response = requests.post(url, json=payload, headers=headers)
    print(f"Status Code: {response.status_code}")
    print(json.dumps(response.json(), indent=4))
except Exception as e:
    print(f"Error: {e}")
