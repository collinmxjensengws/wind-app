import re

# Read the handler.py file
with open('/Users/collinjensen/Desktop/wind-app/lambda/handler.py', 'r') as f:
    content = f.read()

# Extract all station data
pattern = r'\{"lat": ([\d.-]+), "lon": ([\d.-]+), .*?"name": "([^"]+)", "state": "([^"]+)"'
matches = re.findall(pattern, content)

# Generate JavaScript array for frontend
js_stations = []
for lat, lon, name, state in matches:
    js_stations.append(f'      {{lat: {lat}, lon: {lon}, name: "{name}"}}')

print("const stations = [")
print(",\n".join(js_stations))
print("    ];")
print(f"\n// Total: {len(matches)} stations")