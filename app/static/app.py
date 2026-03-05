import sqlite3
import pandas as pd
import folium
from flask import Flask, request, render_template_string
import math

app = Flask(__name__)
DB_FILE = "nyc_food_safety.db"

# -------------------
# Helper: Distance
# -------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 3959  # miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1-a)))

# -------------------
# Get filtered data
# -------------------
def get_data(q=None, boro=None, grade=None, risk=None, lat=None, lon=None, radius=None, limit=2000):
    conn = sqlite3.connect(DB_FILE)
    query = """
        SELECT CAMIS, DBA, BORO, GRADE, Risk_Flag, Latitude, Longitude, [CUISINE DESCRIPTION]
        FROM inspections
        WHERE Latitude IS NOT NULL AND Longitude IS NOT NULL
    """
    
    if q:
        query += f" AND (DBA LIKE '%{q}%' OR [CUISINE DESCRIPTION] LIKE '%{q}%')"
    if boro:
        query += f" AND BORO='{boro}'"
    if grade:
        query += f" AND GRADE='{grade}'"
    if risk:
        query += f" AND Risk_Flag='{risk}'"
    if limit > 0:
        query += f" LIMIT {limit}"
    
    df = pd.read_sql_query(query, conn)
    conn.close()

    # If "near me" filter applied
    if lat and lon and radius:
        df['distance'] = df.apply(lambda row: haversine(lat, lon, row['Latitude'], row['Longitude']), axis=1)
        df = df[df['distance'] <= radius]

    return df

# -------------------
# Flask Route
# -------------------
@app.route("/")
def index():
    q = request.args.get("q", "")
    boro = request.args.get("boro", "")
    grade = request.args.get("grade", "")
    risk = request.args.get("risk", "")
    limit = int(request.args.get("limit", 2000))
    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)
    radius = request.args.get("radius", type=int)

    df = get_data(q=q, boro=boro, grade=grade, risk=risk, lat=lat, lon=lon, radius=radius, limit=limit)

    # Create map
    m = folium.Map(location=[40.7128, -74.0060], zoom_start=11)
    for _, row in df.iterrows():
        popup = f"<b>{row['DBA']}</b><br>Borough: {row['BORO']}<br>Grade: {row['GRADE']}<br>Risk: {row['Risk_Flag']}<br>Cuisine: {row['CUISINE DESCRIPTION']}"
        folium.Marker([row['Latitude'], row['Longitude']], popup=popup).add_to(m)
    map_html = m._repr_html_()

    TEMPLATE = """
    <!doctype html>
    <html>
    <head><title>NYC Food Safety Map</title></head>
    <body>
      <h2>NYC Food Safety Map — Search & Filters</h2>
      <form method="get" action="/">
        Search: <input type="text" name="q" value="{{q}}">
        Borough: <input type="text" name="boro" value="{{boro}}">
        Grade: <input type="text" name="grade" value="{{grade}}">
        Risk: <input type="text" name="risk" value="{{risk}}">
        Limit: <input type="number" name="limit" value="{{limit}}">
        <button type="submit">Search</button>
      </form>
      {{ map_html|safe }}
    </body>
    </html>
    """

    return render_template_string(TEMPLATE, q=q, boro=boro, grade=grade, risk=risk, limit=limit, map_html=map_html)

if __name__ == "__main__":
    app.run(debug=True)
