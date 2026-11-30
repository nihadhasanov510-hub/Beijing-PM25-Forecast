import os, json, time, joblib, urllib.request, urllib.parse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, streamlit as st
import plotly.graph_objects as go
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

st.set_page_config(page_title="AirWatch | Beijing PM2.5 forecast and world air quality", page_icon="🌫️", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={"Get help": None, "Report a bug": None})

BASE = os.path.dirname(os.path.abspath(__file__))   # files are looked up next to this script


def P(name):
    return os.path.join(BASE, name)


# ---------------- FILE CHECK ----------------
for f in ("model.joblib", "test_data.csv", "metrics.json"):
    if not os.path.exists(P(f)):
        st.error(f"{f} not found. Looking in: {BASE}")
        st.write("Files in this folder:", sorted(os.listdir(BASE)))
        st.stop()


# ---------------- LOADING (cached, so it does not rerun on every click) ----------------
@st.cache_resource
def load_model():
    return joblib.load(P("model.joblib"))


@st.cache_data
def load_metrics():
    with open(P("metrics.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_predictions():
    M = load_model()
    data = pd.read_csv(P("test_data.csv"), parse_dates=["date"])
    X = data[M["feats"]]
    data["forecast"] = M["mid"].predict(X)
    data["lower"] = M["lo"].predict(X) - M["shift"]
    data["upper"] = M["hi"].predict(X) + M["shift"]
    data["model_err"] = (data["forecast"] - data["y"]).abs()
    data["persist_err"] = (data["PM2.5"] - data["y"]).abs()
    return data


AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
SUB = {"PM2.5": ("us_aqi_pm2_5", "pm2_5"), "PM10": ("us_aqi_pm10", "pm10"), "NO₂": ("us_aqi_nitrogen_dioxide", "nitrogen_dioxide"),
       "O₃": ("us_aqi_ozone", "ozone"), "SO₂": ("us_aqi_sulphur_dioxide", "sulphur_dioxide"), "CO": ("us_aqi_carbon_monoxide", "carbon_monoxide")}
AQ_VARS = "us_aqi," + ",".join(v for pair in SUB.values() for v in pair)
WX_VARS = "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m"

# Beijing station coordinates (approximate, not part of the dataset)
COORDS = {"Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230), "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
          "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184), "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
          "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407), "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352)}

# (city, country, region, latitude, longitude): major cities plus the capitals of ~175 countries
CITIES = [
    # Asia
    ("Beijing", "China", "Asia", 39.90, 116.40), ("Shanghai", "China", "Asia", 31.23, 121.47), ("Guangzhou", "China", "Asia", 23.13, 113.26),
    ("Chengdu", "China", "Asia", 30.57, 104.07), ("Wuhan", "China", "Asia", 30.59, 114.31), ("Xi'an", "China", "Asia", 34.34, 108.94),
    ("Hong Kong", "China", "Asia", 22.32, 114.17), ("Tokyo", "Japan", "Asia", 35.68, 139.69), ("Osaka", "Japan", "Asia", 34.69, 135.50),
    ("Seoul", "South Korea", "Asia", 37.57, 126.98), ("Taipei", "Taiwan", "Asia", 25.03, 121.57), ("Ulaanbaatar", "Mongolia", "Asia", 47.92, 106.92),
    ("Delhi", "India", "Asia", 28.61, 77.21), ("Mumbai", "India", "Asia", 19.08, 72.88), ("Kolkata", "India", "Asia", 22.57, 88.36),
    ("Chennai", "India", "Asia", 13.08, 80.27), ("Bengaluru", "India", "Asia", 12.97, 77.59), ("Hyderabad", "India", "Asia", 17.39, 78.49),
    ("Karachi", "Pakistan", "Asia", 24.86, 67.01), ("Lahore", "Pakistan", "Asia", 31.55, 74.34), ("Dhaka", "Bangladesh", "Asia", 23.81, 90.41),
    ("Kathmandu", "Nepal", "Asia", 27.72, 85.32), ("Colombo", "Sri Lanka", "Asia", 6.93, 79.86), ("Kabul", "Afghanistan", "Asia", 34.53, 69.17),
    ("Tashkent", "Uzbekistan", "Asia", 41.30, 69.24), ("Almaty", "Kazakhstan", "Asia", 43.24, 76.89), ("Astana", "Kazakhstan", "Asia", 51.17, 71.43),
    ("Bishkek", "Kyrgyzstan", "Asia", 42.87, 74.59), ("Dushanbe", "Tajikistan", "Asia", 38.56, 68.79), ("Bangkok", "Thailand", "Asia", 13.76, 100.50),
    ("Hanoi", "Vietnam", "Asia", 21.03, 105.85), ("Ho Chi Minh City", "Vietnam", "Asia", 10.82, 106.63), ("Jakarta", "Indonesia", "Asia", -6.21, 106.85),
    ("Manila", "Philippines", "Asia", 14.60, 120.98), ("Kuala Lumpur", "Malaysia", "Asia", 3.14, 101.69), ("Singapore", "Singapore", "Asia", 1.35, 103.82),
    ("Yangon", "Myanmar", "Asia", 16.87, 96.20), ("Phnom Penh", "Cambodia", "Asia", 11.56, 104.92),
    # Middle East & Caucasus
    ("Baku", "Azerbaijan", "Middle East & Caucasus", 40.41, 49.87), ("Tbilisi", "Georgia", "Middle East & Caucasus", 41.72, 44.79),
    ("Yerevan", "Armenia", "Middle East & Caucasus", 40.18, 44.51), ("Tehran", "Iran", "Middle East & Caucasus", 35.69, 51.39),
    ("Baghdad", "Iraq", "Middle East & Caucasus", 33.31, 44.37), ("Riyadh", "Saudi Arabia", "Middle East & Caucasus", 24.71, 46.68),
    ("Jeddah", "Saudi Arabia", "Middle East & Caucasus", 21.49, 39.19), ("Dubai", "UAE", "Middle East & Caucasus", 25.20, 55.27),
    ("Doha", "Qatar", "Middle East & Caucasus", 25.29, 51.53), ("Kuwait City", "Kuwait", "Middle East & Caucasus", 29.38, 47.99),
    ("Tel Aviv", "Israel", "Middle East & Caucasus", 32.09, 34.78), ("Amman", "Jordan", "Middle East & Caucasus", 31.95, 35.93),
    ("Istanbul", "Turkey", "Middle East & Caucasus", 41.01, 28.98), ("Ankara", "Turkey", "Middle East & Caucasus", 39.93, 32.86),
    ("Beirut", "Lebanon", "Middle East & Caucasus", 33.89, 35.50), ("Muscat", "Oman", "Middle East & Caucasus", 23.59, 58.41),
    # Europe
    ("London", "UK", "Europe", 51.51, -0.13), ("Paris", "France", "Europe", 48.86, 2.35), ("Berlin", "Germany", "Europe", 52.52, 13.40),
    ("Madrid", "Spain", "Europe", 40.42, -3.70), ("Barcelona", "Spain", "Europe", 41.39, 2.17), ("Rome", "Italy", "Europe", 41.90, 12.50),
    ("Milan", "Italy", "Europe", 45.46, 9.19), ("Athens", "Greece", "Europe", 37.98, 23.73), ("Vienna", "Austria", "Europe", 48.21, 16.37),
    ("Warsaw", "Poland", "Europe", 52.23, 21.01), ("Kyiv", "Ukraine", "Europe", 50.45, 30.52), ("Moscow", "Russia", "Europe", 55.76, 37.62),
    ("Saint Petersburg", "Russia", "Europe", 59.93, 30.34), ("Stockholm", "Sweden", "Europe", 59.33, 18.07), ("Oslo", "Norway", "Europe", 59.91, 10.75),
    ("Helsinki", "Finland", "Europe", 60.17, 24.94), ("Copenhagen", "Denmark", "Europe", 55.68, 12.57), ("Amsterdam", "Netherlands", "Europe", 52.37, 4.90),
    ("Brussels", "Belgium", "Europe", 50.85, 4.35), ("Lisbon", "Portugal", "Europe", 38.72, -9.14), ("Dublin", "Ireland", "Europe", 53.35, -6.26),
    ("Prague", "Czechia", "Europe", 50.08, 14.44), ("Budapest", "Hungary", "Europe", 47.50, 19.04), ("Bucharest", "Romania", "Europe", 44.43, 26.10),
    ("Sofia", "Bulgaria", "Europe", 42.70, 23.32), ("Belgrade", "Serbia", "Europe", 44.79, 20.45), ("Zurich", "Switzerland", "Europe", 47.38, 8.54),
    ("Reykjavik", "Iceland", "Europe", 64.15, -21.94), ("Minsk", "Belarus", "Europe", 53.90, 27.57),
    # Africa
    ("Cairo", "Egypt", "Africa", 30.04, 31.24), ("Lagos", "Nigeria", "Africa", 6.52, 3.38), ("Kinshasa", "DR Congo", "Africa", -4.44, 15.27),
    ("Johannesburg", "South Africa", "Africa", -26.20, 28.05), ("Cape Town", "South Africa", "Africa", -33.92, 18.42), ("Nairobi", "Kenya", "Africa", -1.29, 36.82),
    ("Addis Ababa", "Ethiopia", "Africa", 9.03, 38.74), ("Accra", "Ghana", "Africa", 5.60, -0.19), ("Dakar", "Senegal", "Africa", 14.72, -17.47),
    ("Casablanca", "Morocco", "Africa", 33.57, -7.59), ("Algiers", "Algeria", "Africa", 36.75, 3.06), ("Tunis", "Tunisia", "Africa", 36.81, 10.18),
    ("Khartoum", "Sudan", "Africa", 15.50, 32.56), ("Dar es Salaam", "Tanzania", "Africa", -6.79, 39.21), ("Luanda", "Angola", "Africa", -8.84, 13.23),
    ("Kampala", "Uganda", "Africa", 0.35, 32.58), ("Abidjan", "Ivory Coast", "Africa", 5.36, -4.01), ("N'Djamena", "Chad", "Africa", 12.13, 15.06),
    ("Antananarivo", "Madagascar", "Africa", -18.88, 47.51), ("Lusaka", "Zambia", "Africa", -15.39, 28.32), ("Harare", "Zimbabwe", "Africa", -17.83, 31.05),
    ("Bamako", "Mali", "Africa", 12.64, -8.00),
    # North America
    ("New York", "USA", "North America", 40.71, -74.01), ("Los Angeles", "USA", "North America", 34.05, -118.24), ("Chicago", "USA", "North America", 41.88, -87.63),
    ("Houston", "USA", "North America", 29.76, -95.37), ("Phoenix", "USA", "North America", 33.45, -112.07), ("Miami", "USA", "North America", 25.76, -80.19),
    ("Seattle", "USA", "North America", 47.61, -122.33), ("San Francisco", "USA", "North America", 37.77, -122.42), ("Denver", "USA", "North America", 39.74, -104.99),
    ("Atlanta", "USA", "North America", 33.75, -84.39), ("Washington DC", "USA", "North America", 38.91, -77.04), ("Anchorage", "USA", "North America", 61.22, -149.90),
    ("Toronto", "Canada", "North America", 43.65, -79.38), ("Vancouver", "Canada", "North America", 49.28, -123.12), ("Montreal", "Canada", "North America", 45.50, -73.57),
    ("Mexico City", "Mexico", "North America", 19.43, -99.13), ("Guadalajara", "Mexico", "North America", 20.66, -103.35), ("Havana", "Cuba", "North America", 23.11, -82.37),
    ("Panama City", "Panama", "North America", 8.98, -79.52), ("Guatemala City", "Guatemala", "North America", 14.63, -90.51),
    # South America
    ("Sao Paulo", "Brazil", "South America", -23.55, -46.63), ("Rio de Janeiro", "Brazil", "South America", -22.91, -43.17), ("Brasilia", "Brazil", "South America", -15.79, -47.88),
    ("Manaus", "Brazil", "South America", -3.12, -60.02), ("Buenos Aires", "Argentina", "South America", -34.60, -58.38), ("Lima", "Peru", "South America", -12.05, -77.04),
    ("Bogota", "Colombia", "South America", 4.71, -74.07), ("Medellin", "Colombia", "South America", 6.24, -75.58), ("Santiago", "Chile", "South America", -33.45, -70.67),
    ("Caracas", "Venezuela", "South America", 10.48, -66.90), ("Quito", "Ecuador", "South America", -0.18, -78.47), ("La Paz", "Bolivia", "South America", -16.50, -68.15),
    ("Montevideo", "Uruguay", "South America", -34.90, -56.16),
    # Oceania
    ("Sydney", "Australia", "Oceania", -33.87, 151.21), ("Melbourne", "Australia", "Oceania", -37.81, 144.96), ("Brisbane", "Australia", "Oceania", -27.47, 153.03),
    ("Perth", "Australia", "Oceania", -31.95, 115.86), ("Auckland", "New Zealand", "Oceania", -36.85, 174.76), ("Port Moresby", "Papua New Guinea", "Oceania", -9.44, 147.18),
    ("Suva", "Fiji", "Oceania", -18.14, 178.44),
    # ---- more countries: capitals ----
    # Asia
    ("Bandar Seri Begawan", "Brunei", "Asia", 4.89, 114.94), ("Vientiane", "Laos", "Asia", 17.97, 102.63), ("Thimphu", "Bhutan", "Asia", 27.47, 89.64),
    ("Male", "Maldives", "Asia", 4.18, 73.51), ("Pyongyang", "North Korea", "Asia", 39.02, 125.75), ("Ashgabat", "Turkmenistan", "Asia", 37.96, 58.38),
    ("Dili", "Timor-Leste", "Asia", -8.56, 125.57),
    # Middle East & Caucasus
    ("Damascus", "Syria", "Middle East & Caucasus", 33.51, 36.28), ("Sanaa", "Yemen", "Middle East & Caucasus", 15.37, 44.19),
    ("Manama", "Bahrain", "Middle East & Caucasus", 26.23, 50.59),
    # Europe
    ("Tirana", "Albania", "Europe", 41.33, 19.82), ("Andorra la Vella", "Andorra", "Europe", 42.51, 1.52), ("Sarajevo", "Bosnia and Herzegovina", "Europe", 43.86, 18.41),
    ("Zagreb", "Croatia", "Europe", 45.81, 15.98), ("Nicosia", "Cyprus", "Europe", 35.19, 33.38), ("Tallinn", "Estonia", "Europe", 59.44, 24.75),
    ("Riga", "Latvia", "Europe", 56.95, 24.11), ("Vaduz", "Liechtenstein", "Europe", 47.14, 9.52), ("Vilnius", "Lithuania", "Europe", 54.69, 25.28),
    ("Luxembourg", "Luxembourg", "Europe", 49.61, 6.13), ("Valletta", "Malta", "Europe", 35.90, 14.51), ("Chisinau", "Moldova", "Europe", 47.01, 28.86),
    ("Monaco", "Monaco", "Europe", 43.73, 7.42), ("Podgorica", "Montenegro", "Europe", 42.44, 19.26), ("Skopje", "North Macedonia", "Europe", 42.00, 21.43),
    ("San Marino", "San Marino", "Europe", 43.94, 12.45), ("Bratislava", "Slovakia", "Europe", 48.15, 17.11), ("Ljubljana", "Slovenia", "Europe", 46.06, 14.51),
    # Africa
    ("Porto-Novo", "Benin", "Africa", 6.50, 2.60), ("Gaborone", "Botswana", "Africa", -24.65, 25.91), ("Ouagadougou", "Burkina Faso", "Africa", 12.37, -1.52),
    ("Gitega", "Burundi", "Africa", -3.43, 29.93), ("Yaounde", "Cameroon", "Africa", 3.87, 11.52), ("Praia", "Cape Verde", "Africa", 14.93, -23.51),
    ("Bangui", "Central African Republic", "Africa", 4.36, 18.56), ("Moroni", "Comoros", "Africa", -11.70, 43.26), ("Brazzaville", "Republic of the Congo", "Africa", -4.27, 15.28),
    ("Djibouti", "Djibouti", "Africa", 11.59, 43.15), ("Malabo", "Equatorial Guinea", "Africa", 3.75, 8.78), ("Asmara", "Eritrea", "Africa", 15.34, 38.93),
    ("Mbabane", "Eswatini", "Africa", -26.31, 31.14), ("Libreville", "Gabon", "Africa", 0.39, 9.45), ("Banjul", "Gambia", "Africa", 13.45, -16.58),
    ("Conakry", "Guinea", "Africa", 9.64, -13.58), ("Bissau", "Guinea-Bissau", "Africa", 11.86, -15.60), ("Maseru", "Lesotho", "Africa", -29.31, 27.48),
    ("Monrovia", "Liberia", "Africa", 6.30, -10.80), ("Tripoli", "Libya", "Africa", 32.89, 13.19), ("Lilongwe", "Malawi", "Africa", -13.96, 33.77),
    ("Nouakchott", "Mauritania", "Africa", 18.08, -15.98), ("Port Louis", "Mauritius", "Africa", -20.16, 57.50), ("Maputo", "Mozambique", "Africa", -25.97, 32.57),
    ("Windhoek", "Namibia", "Africa", -22.56, 17.08), ("Niamey", "Niger", "Africa", 13.51, 2.13), ("Kigali", "Rwanda", "Africa", -1.94, 30.06),
    ("Sao Tome", "Sao Tome and Principe", "Africa", 0.34, 6.73), ("Victoria", "Seychelles", "Africa", -4.62, 55.45), ("Freetown", "Sierra Leone", "Africa", 8.48, -13.23),
    ("Mogadishu", "Somalia", "Africa", 2.05, 45.32), ("Juba", "South Sudan", "Africa", 4.85, 31.58), ("Lome", "Togo", "Africa", 6.13, 1.22),
    # North America (incl. Central America and the Caribbean)
    ("Nassau", "Bahamas", "North America", 25.05, -77.36), ("Bridgetown", "Barbados", "North America", 13.10, -59.61), ("Belmopan", "Belize", "North America", 17.25, -88.77),
    ("San Jose", "Costa Rica", "North America", 9.93, -84.08), ("Santo Domingo", "Dominican Republic", "North America", 18.49, -69.93),
    ("San Salvador", "El Salvador", "North America", 13.69, -89.22), ("Port-au-Prince", "Haiti", "North America", 18.54, -72.34),
    ("Tegucigalpa", "Honduras", "North America", 14.07, -87.19), ("Kingston", "Jamaica", "North America", 17.99, -76.79), ("Managua", "Nicaragua", "North America", 12.11, -86.24),
    ("Port of Spain", "Trinidad and Tobago", "North America", 10.66, -61.51),
    # South America
    ("Georgetown", "Guyana", "South America", 6.80, -58.16), ("Asuncion", "Paraguay", "South America", -25.26, -57.58), ("Paramaribo", "Suriname", "South America", 5.85, -55.20),
    # Oceania
    ("Apia", "Samoa", "Oceania", -13.83, -171.76), ("Nukualofa", "Tonga", "Oceania", -21.14, -175.20), ("Port Vila", "Vanuatu", "Oceania", -17.73, 168.32),
    ("Honiara", "Solomon Islands", "Oceania", -9.43, 159.95), ("Ngerulmud", "Palau", "Oceania", 7.50, 134.62), ("Tarawa", "Kiribati", "Oceania", 1.45, 173.03),
    # ---- more cities: big and polluted cities in populous countries ----
    ("Shenzhen", "China", "Asia", 22.54, 114.06), ("Tianjin", "China", "Asia", 39.34, 117.36), ("Chongqing", "China", "Asia", 29.56, 106.55),
    ("Nanjing", "China", "Asia", 32.06, 118.80), ("Hangzhou", "China", "Asia", 30.27, 120.15), ("Shenyang", "China", "Asia", 41.80, 123.43),
    ("Harbin", "China", "Asia", 45.80, 126.53), ("Zhengzhou", "China", "Asia", 34.75, 113.63), ("Qingdao", "China", "Asia", 36.07, 120.38),
    ("Kunming", "China", "Asia", 25.04, 102.71), ("Urumqi", "China", "Asia", 43.83, 87.62), ("Taiyuan", "China", "Asia", 37.87, 112.55),
    ("Jinan", "China", "Asia", 36.65, 117.00), ("Changsha", "China", "Asia", 28.23, 112.94), ("Dalian", "China", "Asia", 38.91, 121.61),
    ("Ahmedabad", "India", "Asia", 23.02, 72.57), ("Pune", "India", "Asia", 18.52, 73.86), ("Jaipur", "India", "Asia", 26.91, 75.79),
    ("Lucknow", "India", "Asia", 26.85, 80.95), ("Kanpur", "India", "Asia", 26.45, 80.35), ("Patna", "India", "Asia", 25.59, 85.14),
    ("Nagpur", "India", "Asia", 21.15, 79.09), ("Surat", "India", "Asia", 21.17, 72.83), ("Bhopal", "India", "Asia", 23.26, 77.41),
    ("Chandigarh", "India", "Asia", 30.73, 76.78), ("Ghaziabad", "India", "Asia", 28.67, 77.45), ("Varanasi", "India", "Asia", 25.32, 82.97),
    ("Islamabad", "Pakistan", "Asia", 33.68, 73.05), ("Faisalabad", "Pakistan", "Asia", 31.42, 73.08), ("Peshawar", "Pakistan", "Asia", 34.02, 71.52),
    ("Chittagong", "Bangladesh", "Asia", 22.36, 91.78), ("Nagoya", "Japan", "Asia", 35.18, 136.91), ("Sapporo", "Japan", "Asia", 43.06, 141.35),
    ("Fukuoka", "Japan", "Asia", 33.59, 130.40), ("Yokohama", "Japan", "Asia", 35.44, 139.64), ("Busan", "South Korea", "Asia", 35.18, 129.08),
    ("Incheon", "South Korea", "Asia", 37.46, 126.71), ("Surabaya", "Indonesia", "Asia", -7.25, 112.75), ("Bandung", "Indonesia", "Asia", -6.92, 107.61),
    ("Medan", "Indonesia", "Asia", 3.59, 98.67), ("Da Nang", "Vietnam", "Asia", 16.05, 108.20), ("Chiang Mai", "Thailand", "Asia", 18.79, 98.98),
    ("Shymkent", "Kazakhstan", "Asia", 42.32, 69.59),
    ("Mashhad", "Iran", "Middle East & Caucasus", 36.30, 59.60), ("Isfahan", "Iran", "Middle East & Caucasus", 32.65, 51.67),
    ("Tabriz", "Iran", "Middle East & Caucasus", 38.08, 46.29), ("Shiraz", "Iran", "Middle East & Caucasus", 29.59, 52.58),
    ("Basra", "Iraq", "Middle East & Caucasus", 30.51, 47.78), ("Mosul", "Iraq", "Middle East & Caucasus", 36.34, 43.13),
    ("Izmir", "Turkey", "Middle East & Caucasus", 38.42, 27.14), ("Bursa", "Turkey", "Middle East & Caucasus", 40.19, 29.06),
    ("Abu Dhabi", "UAE", "Middle East & Caucasus", 24.45, 54.38), ("Ganja", "Azerbaijan", "Middle East & Caucasus", 40.68, 46.36),
    ("Novosibirsk", "Russia", "Europe", 55.03, 82.92), ("Yekaterinburg", "Russia", "Europe", 56.84, 60.60), ("Kazan", "Russia", "Europe", 55.79, 49.12),
    ("Nizhny Novgorod", "Russia", "Europe", 56.33, 44.00), ("Krasnoyarsk", "Russia", "Europe", 56.01, 92.85), ("Kharkiv", "Ukraine", "Europe", 49.99, 36.23),
    ("Odesa", "Ukraine", "Europe", 46.48, 30.73), ("Krakow", "Poland", "Europe", 50.06, 19.94), ("Wroclaw", "Poland", "Europe", 51.11, 17.04),
    ("Munich", "Germany", "Europe", 48.14, 11.58), ("Hamburg", "Germany", "Europe", 53.55, 9.99), ("Marseille", "France", "Europe", 43.30, 5.37),
    ("Naples", "Italy", "Europe", 40.85, 14.27), ("Valencia", "Spain", "Europe", 39.47, -0.38), ("Manchester", "UK", "Europe", 53.48, -2.24),
    ("Glasgow", "UK", "Europe", 55.86, -4.25), ("Rotterdam", "Netherlands", "Europe", 51.92, 4.48), ("Thessaloniki", "Greece", "Europe", 40.64, 22.94),
    ("Ostrava", "Czechia", "Europe", 49.82, 18.26),
    ("Abuja", "Nigeria", "Africa", 9.08, 7.40), ("Durban", "South Africa", "Africa", -29.86, 31.02), ("Mombasa", "Kenya", "Africa", -4.04, 39.67),
    ("Marrakesh", "Morocco", "Africa", 31.63, -8.01), ("Lubumbashi", "DR Congo", "Africa", -11.66, 27.48), ("Alexandria", "Egypt", "Africa", 31.20, 29.92),
    ("Dallas", "USA", "North America", 32.78, -96.80), ("Philadelphia", "USA", "North America", 39.95, -75.17), ("San Diego", "USA", "North America", 32.72, -117.16),
    ("Boston", "USA", "North America", 42.36, -71.06), ("Detroit", "USA", "North America", 42.33, -83.05), ("Minneapolis", "USA", "North America", 44.98, -93.27),
    ("Las Vegas", "USA", "North America", 36.17, -115.14), ("Salt Lake City", "USA", "North America", 40.76, -111.89), ("Fresno", "USA", "North America", 36.74, -119.79),
    ("Calgary", "Canada", "North America", 51.05, -114.07), ("Edmonton", "Canada", "North America", 53.55, -113.49), ("Ottawa", "Canada", "North America", 45.42, -75.70),
    ("Monterrey", "Mexico", "North America", 25.69, -100.32), ("Tijuana", "Mexico", "North America", 32.51, -117.04),
    ("Salvador", "Brazil", "South America", -12.97, -38.51), ("Fortaleza", "Brazil", "South America", -3.73, -38.53), ("Belo Horizonte", "Brazil", "South America", -19.92, -43.94),
    ("Curitiba", "Brazil", "South America", -25.43, -49.27), ("Cordoba", "Argentina", "South America", -31.42, -64.18), ("Cali", "Colombia", "South America", 3.45, -76.53),
    ("Guayaquil", "Ecuador", "South America", -2.17, -79.92), ("Santa Cruz de la Sierra", "Bolivia", "South America", -17.78, -63.18),
    ("Adelaide", "Australia", "Oceania", -34.93, 138.60), ("Canberra", "Australia", "Oceania", -35.28, 149.13), ("Wellington", "New Zealand", "Oceania", -41.29, 174.78),
]
REGION_VIEW = {"World": (20, 15, 1.3), "Asia": (32, 95, 2.4), "Middle East & Caucasus": (33, 47, 3.2), "Europe": (52, 15, 3.0), "Africa": (3, 20, 2.4),
               "North America": (42, -100, 2.3), "South America": (-18, -60, 2.4), "Oceania": (-27, 150, 2.7)}


def _get(url, params, retries=3):
    """API request with timeout and retries. The error text of the service is kept, a 429 (too many requests) waits longer."""
    full = url + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "Beijing-PM25-Forecast-Dashboard/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as ex:
            if hasattr(ex, "read"):
                try:
                    ex = RuntimeError(f"{ex} {ex.read().decode('utf-8')[:200]}")
                except Exception:
                    pass
            last = ex
            if attempt < retries - 1:
                time.sleep((6 if "429" in str(ex) else 1.5) * (attempt + 1))
    raise last


def _listify(js):
    return js if isinstance(js, list) else [js]


def _coords(part):
    return {"latitude": ",".join(str(c[3]) for c in part), "longitude": ",".join(str(c[4]) for c in part)}


def _aq(base, extra):
    """Full pollutant list first; basic list as a fallback."""
    try:
        return _get(AQ_URL, {**base, "current": AQ_VARS, **extra})
    except Exception:
        return _get(AQ_URL, {**base, "current": "us_aqi,pm2_5,pm10", **extra})


def _chunks():
    return [CITIES[i:i + 40] for i in range(0, len(CITIES), 40)]


def _base(part):
    return {**_coords(part), "timezone": "auto"}


@st.cache_data(ttl=3600)   # one piece = up to 40 cities. An error is never cached, so a failed piece is simply retried later.
def _aq_chunk(i):
    part = _chunks()[i]
    r = _listify(_aq(_base(part), {}))
    if len(r) != len(part):
        raise RuntimeError("the air-quality service returned an incomplete answer")
    return r


@st.cache_data(ttl=14400)   # weather: refreshed every 4 hours to stay inside the free API limit
def _wx_chunk(i):
    part = _chunks()[i]
    r = _listify(_get(WX_URL, {**_base(part), "current": WX_VARS, "wind_speed_unit": "ms"}))
    if len(r) != len(part):
        raise RuntimeError("the weather service returned an incomplete answer")
    return r


def _gather(fn, skip=(), workers=2):
    """Run fn for every piece. Returns (list with the result or None for each piece, list of error texts)."""
    errs = []

    def one(i):
        if i in skip:
            return None
        try:
            return fn(i)
        except Exception as ex:
            errs.append(f"{type(ex).__name__}: {ex}")
            return None

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, range(len(_chunks())))), errs


def fetch_world():
    """Live points for all cities. Air quality is required. Weather is optional: a failed piece is retried after 2 minutes."""
    aq, aq_err = _gather(_aq_chunk)
    if all(r is None for r in aq):
        raise RuntimeError(aq_err[0] if aq_err else "no data returned")
    now = time.time()
    skip = {i for i in range(len(aq)) if now - st.session_state.get(f"wx_bad_{i}", 0) < 120}
    wx, wx_err = _gather(_wx_chunk, skip, 1)
    for i, r in enumerate(wx):
        if r is None and i not in skip:
            st.session_state[f"wx_bad_{i}"] = now
    if wx_err:
        st.session_state["wx_error"] = wx_err[0]
    elif not skip and all(r is not None for r in wx):
        st.session_state["wx_error"] = ""
    pts, failed = [], 0
    for part, a_list, w_list in zip(_chunks(), aq, wx):
        if a_list is None:
            failed += len(part)
            continue
        for c, a, w in zip(part, a_list, w_list or [{}] * len(part)):
            p = make_point(c[0], c[1], c[2], c[3], c[4], a, w)
            if p is None:
                failed += 1
            else:
                pts.append(p)
    if not pts:
        raise RuntimeError("no data returned")
    return pts, failed


@st.cache_data(ttl=900)
def fetch_place(lat, lon):
    """Current air quality + weather and the 5-day hourly PM2.5 forecast for one location."""
    base = {"latitude": lat, "longitude": lon, "timezone": "auto"}
    a = _aq(base, {"hourly": "pm2_5", "forecast_days": 5})
    try:
        w = _get(WX_URL, {**base, "current": WX_VARS, "wind_speed_unit": "ms"})
    except Exception:
        w = {}
    return a, w


@st.cache_data(ttl=3600)
def geocode(q):
    js = _get(GEO_URL, {"name": q, "count": 6, "language": "en", "format": "json"})
    return js.get("results") or []


M = load_model()
MT = load_metrics()
data = load_predictions()

# ---------------- COLOURS AND STYLE ----------------
KPI = ".kpi-off"
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {--card: rgba(255,255,255,.80); --card-border: rgba(99,102,241,.22); --soft: #475569; --shadow: rgba(15,23,42,.14);}
@media (prefers-color-scheme: dark) {:root {--card: rgba(30,41,59,.72); --card-border: rgba(148,163,184,.28); --soft: #cbd5e1; --shadow: rgba(0,0,0,.50);}}

html, body, .stApp, p, label, li, h1, h2, h3, h4, button, [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
    font-family: 'Poppins', 'Segoe UI', sans-serif !important;}

/* ---- page background ---- */
.stApp {background: radial-gradient(900px 520px at 6% -8%, rgba(20,184,166,.32), transparent 62%),
                    radial-gradient(820px 500px at 100% 0%, rgba(99,102,241,.30), transparent 58%),
                    radial-gradient(900px 620px at 55% 110%, rgba(236,72,153,.22), transparent 60%), #eaf0f7 !important;
        background-attachment: fixed !important;}
@media (prefers-color-scheme: dark) {
  .stApp {background: radial-gradient(900px 520px at 6% -8%, rgba(20,184,166,.30), transparent 62%),
                      radial-gradient(820px 500px at 100% 0%, rgba(99,102,241,.36), transparent 58%),
                      radial-gradient(900px 620px at 55% 110%, rgba(236,72,153,.24), transparent 60%), #0b1020 !important;
          background-attachment: fixed !important;}}
[data-testid="stHeader"] {background: transparent !important;}
[data-testid="stAppDeployButton"], footer {display: none !important;}
[data-testid="stMainBlockContainer"], .block-container {padding-top: 2.2rem !important; max-width: 1300px;}
::-webkit-scrollbar {width: 10px; height: 10px;}
::-webkit-scrollbar-thumb {background: linear-gradient(180deg,#14b8a6,#6366f1); border-radius: 10px;}

/* ---- headings ---- */
h1 {font-weight: 800 !important; background: linear-gradient(90deg,#0d9488,#4f46e5 55%,#c026d3);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;}
@media (prefers-color-scheme: dark) {h1 {background: linear-gradient(90deg,#5eead4,#a5b4fc,#f0abfc); -webkit-background-clip: text; background-clip: text;}}
h2, h3 {font-weight: 700 !important; color: #0d9488 !important; border-left: 6px solid; border-image: linear-gradient(180deg,#14b8a6,#6366f1) 1;
        padding-left: 14px !important; margin-top: .6rem;}
@media (prefers-color-scheme: dark) {h2, h3 {color: #5eead4 !important;}}
li strong {color: #0d9488;}
@media (prefers-color-scheme: dark) {li strong {color: #5eead4;}}

/* ---- hero banner ---- */
.hero {position: relative; overflow: hidden; padding: 36px 40px; border-radius: 26px; margin-bottom: 26px;
       background: linear-gradient(120deg,#0d9488,#2563eb,#7c3aed,#db2777); background-size: 300% 300%; animation: heroShift 12s ease infinite;
       box-shadow: 0 24px 54px rgba(79,70,229,.38);}
.hero::before {content: ""; position: absolute; width: 360px; height: 360px; border-radius: 50%; background: rgba(255,255,255,.13); right: -90px; top: -150px;}
.hero::after {content: ""; position: absolute; width: 230px; height: 230px; border-radius: 50%; background: rgba(255,255,255,.11); right: 170px; bottom: -140px;}
.hero h1 {position: relative; z-index: 1; margin: 0; padding: 0; font-size: 2.5rem; background: none !important; color: #fff !important;
          -webkit-text-fill-color: #fff !important; text-shadow: 0 4px 18px rgba(0,0,0,.28);}
.hero p {position: relative; z-index: 1; color: #fff; opacity: .95; margin: 10px 0 0 0; font-size: 1.1rem;}
@keyframes heroShift {0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;}}

/* ---- metric cards ---- */
[data-testid="stMetric"] {position: relative; overflow: hidden; background: var(--card); backdrop-filter: blur(8px);
    border: 1px solid var(--card-border); border-radius: 20px; padding: 16px 20px; box-shadow: 0 12px 30px var(--shadow);
    transition: transform .2s ease, box-shadow .2s ease;}
[data-testid="stMetric"]::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 7px; background: linear-gradient(180deg,#14b8a6,#6366f1);}
[data-testid="stMetric"]:hover {transform: translateY(-5px); box-shadow: 0 20px 40px rgba(99,102,241,.32);}
[data-testid="stMetricValue"] {font-weight: 800; font-size: 1.9rem; line-height: 1.25;
    background: linear-gradient(90deg,#0d9488,#4f46e5); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;}
[data-testid="stMetricValue"] > div {overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricLabel"] {font-weight: 600; color: var(--soft);}

/* the 5 home KPI cards: one vivid colour each */
§ [data-testid="stMetric"] {border: none; box-shadow: 0 16px 34px rgba(15,23,42,.28); min-height: 128px;}
§ [data-testid="stMetric"]::before {display: none;}
§ [data-testid="stMetricLabel"], § [data-testid="stMetricLabel"] * {color: rgba(255,255,255,.95) !important;}
§ [data-testid="stMetricValue"] {background: none !important; -webkit-text-fill-color: #fff !important; color: #fff !important; font-size: 1.55rem;}
§ [data-testid="stMetricDelta"] {color: #fff !important; background: rgba(255,255,255,.24); border-radius: 999px; padding: 2px 12px; width: fit-content;}
§ [data-testid="stMetricDelta"] * {color: #fff !important;}
§ > [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {background: linear-gradient(135deg,#14b8a6,#0891b2);}
§ > [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {background: linear-gradient(135deg,#3b82f6,#6366f1);}
§ > [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {background: linear-gradient(135deg,#8b5cf6,#d946ef);}
§ > [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {background: linear-gradient(135deg,#f97316,#f43f5e);}
§ > [data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] {background: linear-gradient(135deg,#f59e0b,#ef4444);}

/* ---- sidebar ---- */
[data-testid="stSidebar"] {background: linear-gradient(185deg,#0f172a 0%,#1e1b4b 52%,#115e59 100%) !important; border-right: 1px solid rgba(255,255,255,.10);}
[data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {background: transparent !important;}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color: #e2e8f0 !important;}
[data-testid="stSidebar"] h2 {border: none !important; border-image: none !important; padding-left: 0 !important; font-size: 1.8rem; font-weight: 800 !important;
    color: #5eead4 !important; -webkit-text-fill-color: #5eead4 !important; background: none !important; text-shadow: 0 0 22px rgba(94,234,212,.55);}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {gap: 10px !important;}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {width: 100%; margin: 0 !important; padding: 12px 16px !important; cursor: pointer;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); border-radius: 14px; transition: all .2s ease;}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {background: rgba(255,255,255,.18); transform: translateX(6px);}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
    background: linear-gradient(90deg,#14b8a6,#6366f1 70%,#a855f7); border-color: transparent; box-shadow: 0 10px 24px rgba(99,102,241,.60);}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {display: none !important;}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {font-weight: 600; font-size: 1rem;}

/* ---- widgets ---- */
[data-testid="stSlider"], [data-testid="stMainBlockContainer"] [data-testid="stRadio"], [data-testid="stMainBlockContainer"] [data-testid="stCheckbox"] {filter: hue-rotate(172deg) saturate(1.3);}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {border-radius: 14px; border: 1px solid rgba(99,102,241,.40); box-shadow: 0 6px 16px rgba(99,102,241,.14);}
[data-testid="stDownloadButton"] button {background: linear-gradient(90deg,#14b8a6,#6366f1) !important; border: none !important; border-radius: 999px;
    padding: .6rem 1.6rem; box-shadow: 0 10px 24px rgba(99,102,241,.45); transition: transform .2s ease;}
[data-testid="stDownloadButton"] button:hover {transform: translateY(-3px) scale(1.03);}
[data-testid="stDownloadButton"] button * {color: #fff !important; font-weight: 700;}

/* ---- alerts ---- */
[data-testid="stAlert"] {border-radius: 18px; overflow: hidden; box-shadow: 0 10px 26px var(--shadow);}
[data-testid="stAlertContainer"] {border: none !important; font-weight: 600;}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {background: linear-gradient(90deg,#fee2e2,#ffe4e6); border-left: 9px solid #ef4444 !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {background: linear-gradient(90deg,#fef3c7,#ffedd5); border-left: 9px solid #f59e0b !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {background: linear-gradient(90deg,#dcfce7,#ccfbf1); border-left: 9px solid #10b981 !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) p {color: #991b1b !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) p {color: #92400e !important;}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) p {color: #065f46 !important;}

/* ---- charts, video, tables ---- */
[data-testid="stImage"] img {border-radius: 22px; background: #fff; box-shadow: 0 16px 38px var(--shadow);}
video {border-radius: 22px; box-shadow: 0 20px 48px rgba(0,0,0,.35);}
[data-testid="stTable"] table {border-collapse: separate; border-spacing: 0; border-radius: 18px; overflow: hidden; box-shadow: 0 12px 30px var(--shadow);}
[data-testid="stTable"] thead th {background: linear-gradient(90deg,#0d9488,#4f46e5); color: #fff !important; font-weight: 700; padding: 12px 16px;}
[data-testid="stTable"] td, [data-testid="stTable"] th {border: none !important;}
[data-testid="stTable"] tbody tr:nth-child(even) td {background: rgba(99,102,241,.08);}
[data-testid="stDataFrame"] {border-radius: 18px; overflow: hidden; box-shadow: 0 12px 30px var(--shadow);}
.daycard {border-radius: 22px; padding: 16px 10px; text-align: center; font-weight: 600; box-shadow: 0 12px 28px rgba(0,0,0,.25); line-height: 1.5;}
.daycard .big {font-size: 2.2rem; font-weight: 800; line-height: 1.2;}
.chip {display: inline-block; padding: 5px 14px; margin: 3px 4px 3px 0; border-radius: 999px; font-weight: 600; font-size: .85rem;}
[data-testid="stDeckGlJsonChart"] {border-radius: 22px; overflow: hidden; box-shadow: 0 16px 38px var(--shadow);}
.rank, .hl, .info, .src, .wxbox, .aqicard, .legendbar, .daycard, .badge, .pill {font-family: 'Poppins', 'Segoe UI', sans-serif !important;}
.aqicard {border-radius: 20px; padding: 18px 20px; box-shadow: 0 14px 32px var(--shadow); margin-bottom: 14px;}
.aqicard .top {display: flex; align-items: center; gap: 16px;}
.aqicard .numbox {background: rgba(255,255,255,.28); border-radius: 12px; padding: 8px 14px; text-align: center; font-size: 2rem; font-weight: 800; min-width: 84px;}
.aqicard .numbox small {display: block; font-size: .65rem; font-weight: 600;}
.aqicard .cat {font-size: 1.3rem; font-weight: 800;}
.aqicard .bot {display: flex; justify-content: space-between; gap: 10px; margin-top: 14px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,.45);}
.wxbox {background: var(--card); border: 1px solid var(--card-border); border-radius: 18px; padding: 8px 18px; box-shadow: 0 10px 26px var(--shadow); margin-bottom: 12px;}
.wxrow {display: flex; justify-content: space-between; padding: 9px 0; border-bottom: 1px solid var(--card-border);}
.wxrow:last-child {border-bottom: none;}
.legendbar {display: flex; border-radius: 12px; overflow: hidden; font-size: .78rem; font-weight: 600; text-align: center; margin-top: 8px;}
.legendbar div {flex: 1; padding: 7px 4px;}
.rank {background: var(--card); border: 1px solid var(--card-border); border-radius: 20px; padding: 6px 20px 10px; box-shadow: 0 12px 30px var(--shadow);}
.rank .rh, .rank .rr {display: grid; grid-template-columns: 38px 1fr 76px; align-items: center; padding: 10px 0; border-bottom: 1px solid var(--card-border);}
.rank .rh {font-size: .8rem; opacity: .7;}
.rank .rr:last-child {border-bottom: none;}
.rank small {opacity: .65; margin-left: 8px; font-weight: 400;}
.pill {display: inline-block; text-align: center; min-width: 58px; padding: 4px 10px; border-radius: 8px; font-weight: 800;}
.hl {border-radius: 18px; padding: 18px 22px; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; font-weight: 700;}
.hl .tag {font-weight: 800; margin-right: 14px; opacity: .8;}
.info {background: var(--card); border: 1px solid var(--card-border); border-radius: 20px; padding: 18px 20px; box-shadow: 0 12px 30px var(--shadow); height: 100%;}
.info h4 {margin: 0 0 8px 0; color: #0d9488;}
.srcgrid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
.src {background: var(--card); border: 1px solid var(--card-border); border-radius: 18px; padding: 20px 10px; text-align: center; font-weight: 600; box-shadow: 0 10px 26px var(--shadow);}
.src .ic {font-size: 2.1rem; display: block; margin-bottom: 8px;}
.badge {display: inline-block; padding: 8px 20px; border-radius: 999px; font-weight: 700; font-size: 1.15rem; box-shadow: 0 8px 20px rgba(0,0,0,.25);}
</style>
""".replace("§", KPI)
st.markdown(CSS, unsafe_allow_html=True)

CSS2 = """
<style>
#MainMenu {visibility: hidden;}
.stApp {background: #f5f7fb !important;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {display: none !important;}
h1 {background: none !important; -webkit-text-fill-color: #1b2a49 !important; color: #1b2a49 !important;}
h2, h3 {color: #1b2a49 !important; border-left: 4px solid #1d4ed8; border-image: none !important; padding-left: 12px !important;}
li strong {color: #1d4ed8 !important;}
.hero {background: linear-gradient(120deg,#1e3a8a,#2563eb 60%,#0ea5e9) !important; animation: none !important; box-shadow: 0 12px 30px rgba(37,99,235,.25) !important;}
[data-testid="stMetric"] {border-radius: 14px; box-shadow: 0 2px 10px var(--shadow);}
[data-testid="stMetric"]::before {background: #1d4ed8 !important;}
[data-testid="stMetricValue"] {background: none !important; -webkit-text-fill-color: #1b2a49 !important; color: #1b2a49 !important;}
.aqicard, .wxbox, .rank, .info, .src {border-radius: 14px; box-shadow: 0 2px 10px var(--shadow) !important;}
.brand {font-size: 1.9rem; font-weight: 800; color: #1b2a49; line-height: 1.1; padding: 4px 0;}
.brand b {color: #e53935;}
.brand small {display: block; font-size: .8rem; font-weight: 500; color: #64748b; margin-top: 3px;}
.sect {font-weight: 700; color: #475569; padding-top: 8px;}
.footer {margin-top: 40px; padding: 18px 0; border-top: 1px solid #e5e7eb; color: #64748b; font-size: .85rem; text-align: center;}
/* top navigation: the page radio and the language radio */
[data-testid="stSlider"], [data-testid="stMainBlockContainer"] [data-testid="stRadio"], [data-testid="stMainBlockContainer"] [data-testid="stCheckbox"], .st-key-project, .st-key-world, .st-key-lang, .st-key-project [data-testid="stRadio"], .st-key-world [data-testid="stRadio"], .st-key-lang [data-testid="stRadio"] {filter: none !important;}
.st-key-project [data-testid="stRadioGroup"], .st-key-world [data-testid="stRadioGroup"], .st-key-lang [data-testid="stRadioGroup"] {gap: 6px !important; flex-wrap: wrap;}
.st-key-project label[data-testid="stRadioOption"], .st-key-world label[data-testid="stRadioOption"], .st-key-lang label[data-testid="stRadioOption"] {
    margin: 0 !important; padding: 8px 16px !important; cursor: pointer; background: #fff; border: 1px solid #dbe2ea; border-radius: 999px; transition: all .15s ease;}
.st-key-project label[data-testid="stRadioOption"]:hover, .st-key-world label[data-testid="stRadioOption"]:hover {background: #eaf1ff;}
.st-key-project label[data-selected="true"], .st-key-world label[data-selected="true"], .st-key-lang label[data-selected="true"] {background: #1d4ed8; border-color: #1d4ed8;}
.st-key-project label[data-selected="true"] p, .st-key-world label[data-selected="true"] p, .st-key-lang label[data-selected="true"] p {color: #fff !important;}
.st-key-project label[data-testid="stRadioOption"] > div > div:first-child, .st-key-world label[data-testid="stRadioOption"] > div > div:first-child,
.st-key-lang label[data-testid="stRadioOption"] > div > div:first-child {display: none !important;}
.st-key-project label p, .st-key-world label p {font-weight: 600; font-size: .95rem;}
</style>
"""
st.markdown(CSS2, unsafe_allow_html=True)


def pct(x):
    return f"{x:.1%}"


# PM2.5 breakpoints (US EPA AQI, 2024 revision, µg/m³)
LIMITS = [9, 35.4, 55.4, 125.4, 225.4]
NAMES = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad", "#7b241c"]
EDGES = [0, 9, 35.4, 55.4, 125.4, 225.4, 300]
BANDS = [(EDGES[i], EDGES[i + 1], COLORS[i]) for i in range(6)]


def cat_idx(x):
    return sum(x > lim for lim in LIMITS)


def cat_name(x):
    return NAMES[cat_idx(x)]


def badge(x):   # coloured category label
    i = cat_idx(x)
    fg = "#222" if i == 1 else "white"
    return f'<span class="badge" style="background:{COLORS[i]}; color:{fg}">{NAMES[i]}</span>'


# ---------------- MAP / CARD HELPERS ----------------
AQI_LIMITS = [50, 100, 150, 200, 300]
DIRS16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def aqi_idx(a):
    return sum(a > lim for lim in AQI_LIMITS)


def compass(deg):
    return DIRS16[int(((deg % 360) + 11.25) // 22.5) % 16]


def fmt(v, unit="", nd=0):
    try:
        return "n/a" if v is None or pd.isna(v) else f"{float(v):.{nd}f}{unit}"
    except (TypeError, ValueError):
        return "n/a"


def pill(v, i):
    return f'<span class="pill" style="background:{COLORS[i]}; color:{"#222" if i == 1 else "#fff"}">{v:.0f}</span>'


def legend_strip():
    segs = "".join(f'<div style="background:{c}; color:{"#222" if i == 1 else "#fff"}">{n}</div>' for i, (n, c) in enumerate(zip(NAMES, COLORS)))
    return f'<div class="legendbar">{segs}</div>'


def aqi_card(number, small, idx, main, conc_txt):
    fg = "#222" if idx == 1 else "#fff"
    return (f'<div class="aqicard" style="background:{COLORS[idx]}; color:{fg}"><div class="top"><div class="numbox">{number}<small>{small}</small></div>'
            f'<div class="cat">{NAMES[idx]}</div></div><div class="bot"><span>Main pollutant: <b>{main}</b></span><b>{conc_txt}</b></div></div>')


def wx_box(rows):
    inner = "".join(f'<div class="wxrow"><span>{a}</span><b>{b}</b></div>' for a, b in rows)
    return f'<div class="wxbox">{inner}</div>'


def make_point(name, country, region, la, lo, a, w):
    """One map point from an Open-Meteo air-quality (a) and weather (w) response; None if there is no AQI value."""
    c, wc = (a or {}).get("current") or {}, (w or {}).get("current") or {}
    try:
        aqi = float(c.get("us_aqi"))
    except (TypeError, ValueError):
        return None
    if pd.isna(aqi):
        return None
    subs = {k: c[v[0]] for k, v in SUB.items() if c.get(v[0]) is not None}
    if subs:
        main = max(subs, key=subs.get)
        conc = c.get(SUB[main][1])
    elif c.get("pm2_5") is not None:
        main, conc = "PM2.5", c.get("pm2_5")
    elif c.get("pm10") is not None:
        main, conc = "PM10", c.get("pm10")
    else:
        main, conc = "n/a", None
    i = aqi_idx(aqi)
    return dict(name=name, country=country, region=region, lat=la, lon=lo, value=aqi, idx=i, label=f"{aqi:.0f}",
                wd=wc.get("wind_direction_10m"), ws=wc.get("wind_speed_10m"), main=main, conc=conc, subs=subs, time=c.get("time"),
                temp=wc.get("temperature_2m"), hum=wc.get("relative_humidity_2m"), pres=wc.get("surface_pressure"),
                hover=f"<b>{name}</b>{', ' + country if country else ''}<br>US AQI {aqi:.0f} ({NAMES[i]})<br>Main pollutant: {main}")


def beijing_points(today):
    pts = []
    for _, r in today.iterrows():
        la, lo = COORDS[r["station"]]
        wd = float(np.degrees(np.arctan2(r["wd_sin"], r["wd_cos"])) % 360)
        fc = float(r["forecast"])
        pts.append(dict(name=r["station"], lat=la, lon=lo, value=fc, idx=cat_idx(fc), label=f"{fc:.0f}", wd=wd, ws=float(r["WSPM"]),
                        hover=(f"<b>{r['station']}</b><br>Forecast: {fc:.0f} µg/m³ ({cat_name(fc)})<br>"
                               f"80% interval: {max(r['lower'], 0):.0f}–{r['upper']:.0f}<br>Actual: {r['y']:.0f}"), row=r))
    return pts


def wind_trace(SC, pts, base, per_ms):
    lat, lon = [], []
    for r in pts:
        wd, ws = r.get("wd"), r.get("ws")
        if wd is None or ws is None or pd.isna(wd) or pd.isna(ws):
            continue
        h = np.radians((wd + 180) % 360)          # arrows point where the wind blows to
        d = base + per_ms * ws
        k = max(np.cos(np.radians(r["lat"])), 0.2)
        tip_la, tip_lo = r["lat"] + d * np.cos(h), r["lon"] + d * np.sin(h) / k
        lat += [r["lat"], tip_la, None]
        lon += [r["lon"], tip_lo, None]
        for s in (150, -150):
            a = h + np.radians(s)
            lat += [tip_la, tip_la + 0.35 * d * np.cos(a), None]
            lon += [tip_lo, tip_lo + 0.35 * d * np.sin(a) / k, None]
    return SC(lat=lat, lon=lon, mode="lines", line=dict(width=2.5, color="#1d4ed8"), hoverinfo="skip", name="Wind")


def make_map(pts, selected, center, zoom, size, wind_cfg=None, height=600, labels=True):
    new = hasattr(go, "Scattermap")
    SC = go.Scattermap if new else go.Scattermapbox
    fig = go.Figure()
    sel = [r for r in pts if r["name"] == selected]
    if sel:
        fig.add_trace(SC(lat=[sel[0]["lat"]], lon=[sel[0]["lon"]], mode="markers", marker=dict(size=size + 20, color="#0f172a", opacity=0.35),
                         hoverinfo="skip", name="Selected"))
    if wind_cfg:
        fig.add_trace(wind_trace(SC, pts, *wind_cfg))
    for i in range(6):
        grp = [r for r in pts if r["idx"] == i]
        if not grp:
            continue
        kw = dict(mode="markers+text", text=[r["label"] for r in grp], textfont=dict(color="#222" if i == 1 else "white", size=12)) if labels else dict(mode="markers")
        fig.add_trace(SC(lat=[r["lat"] for r in grp], lon=[r["lon"] for r in grp], marker=dict(size=size, color=COLORS[i], opacity=0.93),
                         hovertext=[r["hover"] for r in grp], hoverinfo="text", name=NAMES[i], **kw))
    view = dict(style="carto-positron", center=dict(lat=center[0], lon=center[1]), zoom=zoom)
    fig.update_layout(**({"map": view} if new else {"mapbox": view}), margin=dict(l=0, r=0, t=0, b=0), height=height, showlegend=False)
    return fig


def show_fig(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def place_panel(p):
    """AQI card + weather box + pollutant table for one point."""
    st.markdown(f"#### {p['name']}")
    if p.get("time"):
        st.caption(f"Local time of the reading: {p['time']}")
    st.markdown(aqi_card(f"{p['value']:.0f}", "US AQI", p["idx"], p["main"], fmt(p["conc"], " µg/m³")), unsafe_allow_html=True)
    ws, wd = p["ws"], p["wd"]
    wind_txt = "n/a" if ws is None or wd is None else f"{ws:.1f} m/s from {compass(wd)}"
    st.markdown(wx_box([("🌡️ Temperature", fmt(p["temp"], " °C")), ("💧 Humidity", fmt(p["hum"], " %")), ("🌬️ Wind", wind_txt),
                        ("⏲️ Pressure", fmt(p["pres"], " hPa"))]), unsafe_allow_html=True)
    if p["subs"]:
        with st.expander("All pollutants (US AQI sub-index)"):
            st.dataframe(pd.DataFrame({"Pollutant": list(p["subs"]), "US AQI sub-index": list(p["subs"].values())}), hide_index=True)


def forecast_section(a, name):
    """5-day hourly PM2.5 forecast: daily cards + chart (Open-Meteo / CAMS, not this project's model)."""
    st.subheader(f"{name}: 5-day PM2.5 forecast")
    try:
        h = pd.DataFrame({"time": pd.to_datetime(a["hourly"]["time"]),
                          "pm25": pd.to_numeric(pd.Series(a["hourly"]["pm2_5"]), errors="coerce")}).dropna()
        daily = h.groupby(h["time"].dt.date)["pm25"].agg(["max", "mean"])
        for col, (d, r) in zip(st.columns(len(daily)), daily.iterrows()):
            i = cat_idx(r["max"])
            col.markdown(f'<div class="daycard" style="background:{COLORS[i]}; color:{"#222" if i == 1 else "white"}"><div>{pd.Timestamp(d):%a %d %b}</div>'
                         f'<div class="big">{r["max"]:.0f}</div><div>{NAMES[i]}</div><div style="font-weight:400">daily max µg/m³, avg {r["mean"]:.0f}</div></div>',
                         unsafe_allow_html=True)
        fig = city_chart(h, pd.Timestamp(a["current"]["time"]))
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Hourly PM2.5 forecast from Open-Meteo / CAMS, not from this project's model. Coloured bands are US EPA PM2.5 categories.")
    except Exception as ex:
        st.warning(f"No forecast available for {name} ({type(ex).__name__}).")


def hl_card(p):
    i = p["idx"]
    return (f'<div class="hl" style="background:{COLORS[i]}22; border:1px solid {COLORS[i]}77"><span><span class="tag">Live</span>'
            f'{p["name"]}, {p["country"]}</span>{pill(p["value"], i)}</div>')


# ---------------- CHARTS ----------------
def station_chart(today):
    mid = today["forecast"].to_numpy()
    lo, hi = np.maximum(today["lower"].to_numpy(), 0), today["upper"].to_numpy()
    yy = np.arange(len(today))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(yy, mid, color=[COLORS[cat_idx(v)] for v in mid], height=0.66, edgecolor="white", linewidth=1.5)
    ax.errorbar(mid, yy, xerr=[np.maximum(mid - lo, 0), np.maximum(hi - mid, 0)], fmt="none", ecolor="#4a5568", capsize=3, label="80% interval")
    ax.scatter(today["y"], yy, marker="D", s=40, color="#222", edgecolor="white", zorder=3, label="Actual (next day)")
    ax.set_yticks(yy)
    ax.set_yticklabels(today["station"])
    ax.set_xlabel("PM2.5 (µg/m³)")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e2e8f0")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def city_chart(h, now):
    top = max(60.0, float(h["pm25"].max()) * 1.15)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i in range(6):
        lo_b, hi_b = EDGES[i], (EDGES[i + 1] if i < 5 else top)
        if lo_b < top:
            ax.axhspan(lo_b, min(hi_b, top), color=COLORS[i], alpha=0.18, linewidth=0)
    ax.plot(h["time"], h["pm25"], color="#1d4ed8", lw=2.4, label="PM2.5 forecast")
    ax.axvline(now, color="#222", ls="--", lw=1.5, label="Now")
    ax.set_ylim(0, top)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    return fig


def ang(x):   # PM2.5 -> angle (180° = 0, 0° = 300); square-root scale keeps the low categories visible
    return 180 - 180 * np.sqrt(min(max(x, 0), 300) / 300)


def gauge(mid, lo, hi):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for a, b, c in BANDS:
        ax.add_patch(Wedge((0, 0), 1, ang(b), ang(a), width=0.28, color=c))
    ax.add_patch(Wedge((0, 0), 0.66, ang(hi), ang(max(lo, 0)), width=0.07, color="#4a5568"))   # 80% interval
    t = np.radians(ang(mid))
    ax.plot([0, 0.6 * np.cos(t)], [0, 0.6 * np.sin(t)], color="#7f8c8d", lw=3)
    ax.plot(0.86 * np.cos(t), 0.86 * np.sin(t), "o", ms=11, mfc="#222", mec="white", mew=2)
    ax.plot(0, 0, "o", ms=8, color="#7f8c8d")
    for v, lab in [(0, "0"), (9, "9"), (35.4, "35"), (55.4, "55"), (125.4, "125"), (225.4, "225"), (300, "300+")]:
        a = np.radians(ang(v))
        ax.text(1.13 * np.cos(a), 1.13 * np.sin(a), lab, ha="center", va="center", fontsize=8, color="#888")
    ax.text(0, -0.2, f"{mid:.0f}", ha="center", va="center", fontsize=28, fontweight="bold", color="#ca8a04" if cat_idx(mid) == 1 else COLORS[cat_idx(mid)])
    ax.text(0, -0.35, "µg/m³", ha="center", va="center", fontsize=10, color="#64748b")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.45, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig


def show_gauge(mid, lo, hi):
    fig = gauge(mid, lo, hi)
    st.pyplot(fig)
    plt.close(fig)


# ---------------- NAVIGATION ----------------
HOME, MAP, WORLD, ANIM, FC, WI, ERR, CMP, LIM = ("🏠 Home", "🗺️ Air quality map", "🌍 World air quality", "🎞️ Animation", "📈 Forecast",
                                                  "🔀 What-if scenario", "🔎 Error analysis & cases", "📊 Model comparison", "⚠️ Limitations & sources")
EDA, WHY, UPL, PLAY, ALERT = "🔬 EDA", "🧠 Why this forecast?", "📤 Upload your data", "🧪 Model playground", "🚨 Alert analysis"
DATA = "🗂️ Data & preprocessing"
CITYCMP, TREND, WATCH, HEALTH, XCITY, REPORT = ("🏙️ City trend & comparison", "📉 7-day trend + 5-day forecast", "👀 Watchlist",
                                                "🩺 Health advice", "🔗 Cross-city analysis", "📄 Report")
SECTIONS = {"project": [HOME, DATA, EDA, FC, CMP, ALERT, ERR, REPORT, LIM],
            "world": [WORLD, CITYCMP, XCITY, REPORT]}
PAGE_AZ = {HOME: "🏠 Ana səhifə", MAP: "🗺️ Hava keyfiyyəti xəritəsi", WORLD: "🌍 Dünya hava keyfiyyəti", ANIM: "🎞️ Animasiya", FC: "📈 Proqnoz",
           WI: "🔀 Ssenari (what-if)", ERR: "🔎 Xəta analizi və nümunələr", CMP: "📊 Model müqayisəsi", LIM: "⚠️ Məhdudiyyətlər və mənbələr",
           EDA: "🔬 EDA (kəşfiyyat analizi)", WHY: "🧠 Niyə bu proqnoz?", UPL: "📤 Öz datanı yüklə", PLAY: "🧪 Model meydançası",
           ALERT: "🚨 Xəbərdarlıq analizi", CITYCMP: "🏙️ Şəhər trendi və müqayisəsi", TREND: "📉 7 gün + 5 gün trend", WATCH: "👀 İzlənən şəhərlər",
           HEALTH: "🩺 Sağlamlıq tövsiyələri", DATA: "🗂️ Data və preprocessing", XCITY: "🔗 Şəhərlərarası təhlil", REPORT: "📄 Hesabat"}

# ---------------- LANGUAGE + EXTRA HELPERS ----------------
import io, textwrap
try:
    import docx as _docx
    HAS_DOCX = True
except Exception:
    HAS_DOCX = False

hb, hl = st.columns([5, 1.4])
hb.markdown('<div class="brand">🌫️ Air<b>Watch</b><small>Beijing PM2.5 forecast · live world air quality</small></div>', unsafe_allow_html=True)
hl.radio("Language / Dil", ["EN", "AZ"], horizontal=True, key="lang", label_visibility="collapsed")


def T(en, az):
    """English / Azerbaijani text, depending on the language switch in the sidebar."""
    return az if st.session_state.get("lang") == "AZ" else en


def page_label(p):
    return PAGE_AZ.get(p, p) if st.session_state.get("lang") == "AZ" else p


MONTHS = T("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec", "Yan Fev Mar Apr May İyn İyl Avq Sen Okt Noy Dek").split()
DAYS = T("Mon Tue Wed Thu Fri Sat Sun", "B.e. Ç.a. Çər. C.a. Cümə Şən. Baz.").split()


def hourly_df(a, col="pm2_5"):
    h = a["hourly"]
    return pd.DataFrame({"time": pd.to_datetime(h["time"]), "pm25": pd.to_numeric(pd.Series(h[col]), errors="coerce")}).dropna()


@st.cache_data(ttl=900)
def fetch_trend(lat, lon):
    """Hourly PM2.5: the last 7 days and the next 5 days."""
    return _get(AQ_URL, {"latitude": lat, "longitude": lon, "timezone": "auto", "hourly": "pm2_5", "past_days": 7, "forecast_days": 5,
                         "current": "us_aqi,pm2_5"})


def add_bands(fig, top):
    for i in range(6):
        if EDGES[i] < top:
            fig.add_hrect(y0=EDGES[i], y1=min(EDGES[i + 1] if i < 5 else top, top), fillcolor=COLORS[i], opacity=0.15, line_width=0)


def calc_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(), "R²": 1 - (e ** 2).sum() / ss if ss > 0 else np.nan,
            "Category match %": 100 * (np.searchsorted(LIMITS, y) == np.searchsorted(LIMITS, p)).mean()}


def build_report(section):
    """Title, bullet lines, a table and a figure for the PDF / Word report."""
    now = datetime.now(timezone.utc)
    if section == "project":
        mae_m, mae_p = data["model_err"].mean(), data["persist_err"].mean()
        lines = [T(f"Beijing next-day PM2.5 forecast, test period March 2016 – February 2017 ({data['station'].nunique()} stations, {data['date'].nunique()} days).",
                   f"Pekin üçün növbəti gün PM2.5 proqnozu, test dövrü Mart 2016 – Fevral 2017 ({data['station'].nunique()} stansiya, {data['date'].nunique()} gün)."),
                 T(f"Model MAE {mae_m:.1f} µg/m³ vs persistence {mae_p:.1f} µg/m³ (error reduced by {1 - mae_m / mae_p:.0%}).",
                   f"Model MAE {mae_m:.1f} µg/m³, persistence {mae_p:.1f} µg/m³ (xəta {1 - mae_m / mae_p:.0%} azalıb)."),
                 T(f"80% interval coverage {pct(MT['interval']['test_after'])}, average width {MT['interval']['width']:.0f} µg/m³.",
                   f"80% intervalın əhatə dərəcəsi {pct(MT['interval']['test_after'])}, orta eni {MT['interval']['width']:.0f} µg/m³."),
                 T("Main weakness: sharp peak days are under-forecast.", "Əsas zəiflik: kəskin pik günlər az proqnozlaşdırılır.")]
        tbl = data.groupby("station")[["model_err", "persist_err"]].mean().round(1).reset_index()
        tbl.columns = [T("Station", "Stansiya"), T("Model MAE", "Model MAE"), T("Persistence MAE", "Persistence MAE")]
        fig, ax = plt.subplots(figsize=(8, 4))
        mm = data.groupby(data["date"].dt.to_period("M").astype(str))[["model_err", "persist_err"]].mean()
        mm.columns = ["Model", "Persistence"]
        mm.plot.bar(ax=ax, color=["#0d9488", "#f97316"])
        ax.set_ylabel("MAE (µg/m³)")
        ax.set_xlabel("")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return T("Beijing PM2.5 forecast: report", "Pekin PM2.5 proqnozu: hesabat"), lines, tbl, fig
    pts, failed = fetch_world()
    ranked = sorted(pts, key=lambda p: -p["value"])
    lines = [T(f"Live US AQI for {len(pts)} major cities, {now:%Y-%m-%d %H:%M} UTC.", f"{len(pts)} böyük şəhər üçün canlı US AQI, {now:%Y-%m-%d %H:%M} UTC."),
             T(f"Most polluted right now: {ranked[0]['name']} ({ranked[0]['value']:.0f}). Cleanest: {ranked[-1]['name']} ({ranked[-1]['value']:.0f}).",
               f"İndi ən çirkli: {ranked[0]['name']} ({ranked[0]['value']:.0f}). Ən təmiz: {ranked[-1]['name']} ({ranked[-1]['value']:.0f})."),
             T("Values are Copernicus CAMS model estimates (via Open-Meteo), not station measurements.",
               "Qiymətlər Copernicus CAMS model təxminləridir (Open-Meteo vasitəsilə), stansiya ölçməsi deyil.")]
    tbl = pd.DataFrame([{"#": i, T("City", "Şəhər"): p["name"], T("Country", "Ölkə"): p["country"], "US AQI": round(p["value"])}
                        for i, p in enumerate(ranked[:15], 1)])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top10 = ranked[:10][::-1]
    ax.barh([p["name"] for p in top10], [p["value"] for p in top10], color=[COLORS[p["idx"]] for p in top10])
    ax.set_xlabel("US AQI")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return T("World air quality: report", "Dünya hava keyfiyyəti: hesabat"), lines, tbl, fig


def make_pdf(title, lines, tbl, fig):
    from matplotlib.backends.backend_pdf import PdfPages
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        f1 = plt.figure(figsize=(8.27, 11.69))
        f1.text(0.08, 0.95, title, fontsize=17, fontweight="bold", va="top")
        y = 0.90
        for ln in lines:
            for j, part in enumerate(textwrap.wrap(ln, 95)):
                f1.text(0.08 if j == 0 else 0.10, y, ("• " if j == 0 else "") + part, fontsize=10, va="top")
                y -= 0.025
            y -= 0.01
        ax = f1.add_axes([0.08, 0.06, 0.84, max(0.1, y - 0.10)])
        ax.axis("off")
        t = ax.table(cellText=tbl.values, colLabels=list(tbl.columns), loc="upper center")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(1, 1.3)
        pdf.savefig(f1)
        plt.close(f1)
        pdf.savefig(fig)
    return buf.getvalue()


def make_docx(title, lines, tbl, fig):
    from docx.shared import Inches
    doc = _docx.Document()
    doc.add_heading(title, 0)
    for ln in lines:
        doc.add_paragraph(ln, style="List Bullet")
    t = doc.add_table(rows=1, cols=len(tbl.columns))
    t.style = "Table Grid"
    for i, c in enumerate(tbl.columns):
        t.rows[0].cells[i].text = str(c)
    for row in tbl.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    img = io.BytesIO()
    fig.savefig(img, format="png", dpi=150, bbox_inches="tight")
    img.seek(0)
    doc.add_picture(img, width=Inches(6))
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


# ---------------- FLIP CARDS WITH REAL PHOTOS (Wikimedia Commons) ----------------
import html as _html
from urllib.parse import quote as _q
import streamlit.components.v1 as components


def commons(fname, w=900):
    return f"https://commons.wikimedia.org/wiki/Special:FilePath/{_q(fname)}?width={w}"


def commons_page(fname):
    return f"https://commons.wikimedia.org/wiki/File:{_q(fname)}"


CARD_CSS = """
<style>
body {margin: 0; font-family: 'Segoe UI', Arial, sans-serif; background: transparent;}
.grid {display: grid; grid-template-columns: repeat(%COLS%, 1fr); gap: 16px;}
.card {height: %H%px; perspective: 1100px; cursor: pointer;}
.in {position: relative; width: 100%; height: 100%; transition: transform .7s; transform-style: preserve-3d;}
.card.on .in {transform: rotateY(180deg);}
.card:hover .in {box-shadow: 0 10px 26px rgba(15,23,42,.25);}
.front, .back {position: absolute; inset: 0; backface-visibility: hidden; -webkit-backface-visibility: hidden; border-radius: 18px; overflow: hidden; box-shadow: 0 4px 16px rgba(15,23,42,.18);}
.front {background-size: cover; background-position: center; display: flex; align-items: flex-end;}
.cap {width: 100%; padding: 40px 16px 14px; color: #fff; background: linear-gradient(transparent, rgba(0,0,0,.8)); display: flex; flex-direction: column; gap: 3px;}
.cap b {font-size: 1.05rem;}
.cap small {opacity: .9; font-size: .78rem;}
.back {transform: rotateY(180deg); background: #fff; border: 1px solid #e5e7eb; padding: 18px; overflow-y: auto; box-sizing: border-box; color: #1b2a49;}
.back h4 {margin: 0 0 8px; color: #1d4ed8; font-size: 1.05rem;}
.back p {font-size: %FS%; line-height: 1.55; margin: 0 0 10px;}
.credit {font-size: .7rem; color: #64748b; border-top: 1px solid #eef0f3; padding-top: 6px;}
.credit a {color: #1d4ed8;}
</style>
"""


def flip_cards(cards, cols, height, fs=".88rem"):
    """cards = list of (icon, title, text, commons file name, credit). Click a card to flip it."""
    items = ""
    for ic, title, text, fname, credit in cards:
        items += (f'<div class="card"><div class="in"><div class="front" style="background-image: url(\'{commons(fname)}\'), linear-gradient(135deg, #94a3b8, #475569)">'
                  f'<div class="cap"><b>{ic} {_html.escape(title)}</b></div></div>'
                  f'<div class="back"><h4>{ic} {_html.escape(title)}</h4><p>{_html.escape(text).replace(chr(10), "<br>")}</p></div></div></div>')
    page = (CARD_CSS.replace("%COLS%", str(cols)).replace("%H%", str(height)).replace("%FS%", fs) + f'<div class="grid">{items}</div>'
            "<script>document.querySelectorAll('.card').forEach(c => c.addEventListener('click', () => c.classList.toggle('on')));</script>")
    rows = -(-len(cards) // cols)
    components.html(page, height=rows * (height + 16) + 8)


# icon, English title, Azerbaijani title, Commons file, English text, Azerbaijani text
SOURCES = [
    ("🏭", "Coal burning", "Kömür yandırılması", "Gavin_Power_Plant.jpg",
     "Burning coal in power plants, factories and home heating releases fine particles directly. It also releases sulphur dioxide and nitrogen oxides, which turn into more particles in the air. In regions that heat with coal, the heating season often brings the worst smog.",
     "Elektrik stansiyalarında, zavodlarda və evlərin qızdırılmasında kömür yandırılanda incə hissəciklər birbaşa havaya buraxılır. Eyni zamanda kükürd dioksid və azot oksidləri ayrılır, onlar havada əlavə hissəciklərə çevrilir. Kömürlə qızdıran bölgələrdə qızdırma mövsümündə smoq çox vaxt ən pis olur."),
    ("⛽", "Gasoline engines", "Benzin mühərrikləri", "Automobile_exhaust_gas.jpg",
     "Petrol engines emit fine particles and gases such as nitrogen oxides and volatile organic compounds, which later form more particles and ozone. Old or badly maintained vehicles emit much more.",
     "Benzin mühərrikləri incə hissəciklər və azot oksidləri, uçucu üzvi birləşmələr kimi qazlar buraxır. Bu qazlar sonradan əlavə hissəciklər və ozon əmələ gətirir. Köhnə və pis xidmət olunan nəqliyyat vasitələri xeyli çox çirkləndirir."),
    ("🚚", "Diesel engines", "Dizel mühərrikləri", "Diesel-smoke.jpg",
     "Diesel engines in trucks, buses, generators and machinery emit soot (black carbon) and nitrogen oxides. Diesel exhaust is classified by the WHO's cancer agency (IARC) as carcinogenic to humans.",
     "Yük maşınlarında, avtobuslarda, generatorlarda və texnikada dizel mühərrikləri his (qara karbon) və azot oksidləri buraxır. Dizel işlənmiş qazı ÜST-nin xərçəng agentliyi (IARC) tərəfindən insan üçün xərçəngtörədici sayılır."),
    ("🔥", "Wood and biomass burning", "Odun və biokütlənin yandırılması", "NP_India_burning_48_(6315309342).jpg",
     "Stoves, fireplaces, open fires and the burning of crop residue release smoke full of fine particles. Cooking and heating with wood is a major source of household air pollution in many parts of the world.",
     "Sobalar, kaminlər, açıq odlar və kənd təsərrüfatı qalıqlarının yandırılması incə hissəciklərlə dolu tüstü buraxır. Odunla yemək bişirmək və qızdırmaq dünyanın bir çox yerində məişət hava çirklənməsinin əsas mənbəyidir."),
    ("🚗", "Cars and motorcycles", "Avtomobillər və motosikletlər", "Motorcycles_on_Civic_Boulevard_20080918.jpg",
     "Besides exhaust, vehicles produce particles from brake wear, tyre wear and road dust, so even electric vehicles are not completely free of particle pollution. Dense traffic raises PM2.5 along busy roads.",
     "Egzozdan başqa, nəqliyyat vasitələri əyləc, təkər sürtülməsi və yol tozundan da hissəciklər yaradır, ona görə elektromobillər də hissəcik çirklənməsindən tam azad deyil. Sıx nəqliyyat işlək yollar boyu PM2.5-i artırır."),
    ("🏗️", "Industrial processes", "Sənaye prosesləri", "Ferrybridge_'C'_Power_Station_-_geograph.org.uk_-_35089.jpg",
     "Power generation, cement, steel and chemical plants, mining and construction release dust and fumes. Dust from building sites and quarries adds both coarse and fine particles.",
     "Enerji istehsalı, sement, polad və kimya zavodları, mədənçilik və tikinti toz və tüstü buraxır. Tikinti meydançalarından və karxanalardan çıxan toz həm iri, həm də incə hissəciklər əlavə edir."),
    ("🌲", "Wildfires", "Meşə yanğınları", "McCash_Fire_and_Klamath_River_August_25_2021.jpg",
     "Forest and grass fires create thick smoke. The smoke can travel hundreds or even thousands of kilometres, so cities far from the fire can have very bad air.",
     "Meşə və ot yanğınları qalın tüstü yaradır. Tüstü yüzlərlə, hətta minlərlə kilometr məsafəyə yayıla bilər, ona görə yanğından uzaq şəhərlərdə də hava çox pis ola bilər."),
    ("⚗️", "Gas-to-particle reactions in the air", "Havada qazdan hissəciyə çevrilmə reaksiyaları", "Pollution_over_east_China.jpg",
     "Gases such as sulphur dioxide, nitrogen oxides, ammonia and volatile organic compounds react in the air under sunlight and form new particles (sulphates, nitrates, organic aerosols). This 'secondary' PM2.5 is often a large share of the total, even though nothing visible was emitted as a particle.",
     "Kükürd dioksid, azot oksidləri, ammonyak və uçucu üzvi birləşmələr kimi qazlar günəş işığında havada reaksiyaya girib yeni hissəciklər (sulfatlar, nitratlar, üzvi aerozollar) əmələ gətirir. Bu 'ikincili' PM2.5 çox vaxt ümumi miqdarın böyük hissəsini təşkil edir, halbuki ilkin olaraq görünən hissəcik buraxılmayıb."),
]

CREDITS = {"Gavin_Power_Plant.jpg": "see the file page for author and licence", "Automobile_exhaust_gas.jpg": "Ruben de Rijcke, see the file page for licence",
           "Diesel-smoke.jpg": "see the file page for author and licence", "NP_India_burning_48_(6315309342).jpg": "Neil Palmer, see the file page for licence",
           "Motorcycles_on_Civic_Boulevard_20080918.jpg": "see the file page for author and licence",
           "Ferrybridge_'C'_Power_Station_-_geograph.org.uk_-_35089.jpg": "geograph.org.uk contributor, CC BY-SA 2.0",
           "McCash_Fire_and_Klamath_River_August_25_2021.jpg": "Bureau of Land Management, public domain", "Pollution_over_east_China.jpg": "NASA, public domain",
           "Northeast_China_smog_2013-10-21_detail_2013294.0350.jpg": "NASA, public domain", "Misc_pollen.jpg": "Dartmouth Electron Microscope Facility, public domain",
           "Polluted_sunrise_in_Delhi.jpg": "see the file page for author and licence"}


def info_section():
    st.subheader(T("Better understand air pollution", "Hava çirklənməsini daha yaxşı başa düş"))
    st.caption(T("Click a card to flip it and read more.", "Daha çox oxumaq üçün kartın üstünə bas, çevriləcək."))
    rows_ = [("🫁", T("What is PM2.5?", "PM2.5 nədir?"),
              T("Fine particles smaller than 2.5 micrometres, about 30 times thinner than a human hair. They travel deep into the lungs and can enter the bloodstream.\n\n"
                "They come mainly from burning: traffic, coal and wood burning, industry. Many also form in the air from gases such as sulphur dioxide and nitrogen oxides.\n\n"
                "Short-term exposure can irritate the airways and make asthma and heart problems worse. Long-term exposure is linked to lung and heart disease.\n\n"
                "The photo shows thick smog over a city at sunrise. WHO's 2021 guideline: yearly average 5 µg/m³, 24-hour average 15 µg/m³.",
                "Diametri 2,5 mikrometrdən kiçik incə hissəciklərdir, insan saçından təxminən 30 dəfə nazikdir. Ağciyərin dərinliyinə çatır və qana keçə bilər.\n\n"
                "Əsasən yanmadan yaranır: nəqliyyat, kömür və odun yandırılması, sənaye. Çoxu havada kükürd dioksid və azot oksidləri kimi qazlardan da əmələ gəlir.\n\n"
                "Qısa müddətli təsir tənəffüs yollarını qıcıqlandıra, astma və ürək problemlərini ağırlaşdıra bilər. Uzun müddətli təsir ağciyər və ürək xəstəlikləri ilə bağlıdır.\n\n"
                "Şəkil günəş doğanda şəhər üzərində qalın smoqu göstərir. ÜST-nin 2021 təlimatı: illik orta 5 µg/m³, 24 saatlıq orta 15 µg/m³."), "Polluted_sunrise_in_Delhi.jpg"),
             ("🌼", T("What is PM10?", "PM10 nədir?"),
              T("Particles up to 10 micrometres across, such as dust, pollen and mould spores. PM2.5 is a part of PM10.\n\n"
                "Their sources include road and construction dust, wind-blown soil, sea salt, and pollen and spores released by plants.\n\n"
                "Most of them are caught by the nose and throat, so they mostly irritate the nose, throat and upper airways. They can also trigger allergies and asthma attacks.\n\n"
                "The photo is an electron-microscope picture of pollen grains. WHO's 2021 guideline: yearly average 15 µg/m³, 24-hour average 45 µg/m³.",
                "Diametri 10 mikrometrə qədər olan hissəciklərdir: toz, çiçək tozu, kif sporları. PM2.5 PM10-un bir hissəsidir.\n\n"
                "Mənbələrinə yol və tikinti tozu, küləklə qalxan torpaq, dəniz duzu, bitkilərin buraxdığı çiçək tozu və sporlar aiddir.\n\n"
                "Əksəriyyəti burun və boğazda tutulur, ona görə əsasən burun, boğaz və yuxarı tənəffüs yollarını qıcıqlandırır. Allergiya və astma tutmalarına da səbəb ola bilər.\n\n"
                "Şəkil çiçək tozu dənələrinin elektron mikroskop görüntüsüdür. ÜST-nin 2021 təlimatı: illik orta 15 µg/m³, 24 saatlıq orta 45 µg/m³."), "Misc_pollen.jpg"),
             ("☀️", T("What is ozone?", "Ozon nədir?"),
              T("Ground-level ozone (O₃) is not emitted directly. It forms when sunlight reacts with nitrogen oxides and volatile organic compounds from traffic, industry and solvents.\n\n"
                "It irritates the lungs, can cause coughing and chest tightness, and makes asthma worse.\n\n"
                "It is highest on hot, sunny afternoons and usually lower at night and in winter. It is the main part of summer smog. The photo is a NASA satellite image of thick smog over north-eastern China.\n\n"
                "Do not confuse it with the ozone layer high in the sky, which protects us from ultraviolet radiation.",
                "Yer səviyyəsindəki ozon (O₃) birbaşa buraxılmır. Günəş işığı nəqliyyat, sənaye və həlledicilərdən gələn azot oksidləri və uçucu üzvi birləşmələrlə reaksiyaya girəndə əmələ gəlir.\n\n"
                "Ağciyəri qıcıqlandırır, öskürək və sinədə sıxıntı yarada, astmanı ağırlaşdıra bilər.\n\n"
                "İsti, günəşli günorta saatlarında ən yüksək olur, gecə və qışda adətən azdır. Yay smoqunun əsas hissəsidir. Şəkil NASA-nın Çinin şimal-şərqi üzərində qalın smoqu göstərən peyk şəklidir.\n\n"
                "Onu göydə yüksəkdə olan və bizi ultrabənövşəyi şüalardan qoruyan ozon qatı ilə qarışdırma."), "Northeast_China_smog_2013-10-21_detail_2013294.0350.jpg")]
    flip_cards([(ic, h, txt, f, CREDITS[f]) for ic, h, txt, f in rows_], 3, 640, "1rem")


def sources_section():
    st.subheader(T("Primary sources of PM2.5 pollution", "PM2.5 çirklənməsinin əsas mənbələri"))
    st.caption(T("Click a card to flip it and see how this source pollutes the air.", "Bu mənbənin havanı necə çirkləndirdiyini görmək üçün kartın üstünə bas."))
    flip_cards([(ic, T(en, az), T(t_en, t_az), f, CREDITS[f]) for ic, en, az, f, t_en, t_az in SOURCES], 4, 330)


sec = st.session_state.get("section")

# start screen: two choices
if sec is None:
    import random
    rnd = random.Random(7)       # fixed seed: the picture does not change on every rerun
    CYCLE = 26                   # seconds for one clean -> smoggy -> clean cycle
    PROFILE = [(0, 25), (30, 90), (42, 140), (55, 185), (68, 185), (80, 100), (92, 45), (100, 25)]   # (time %, AQI)
    CAT_COL = ["#a8e05f", "#fdd64b", "#ff9b57", "#fe6a69"]

    def aqi_at(t):
        for (t0, v0), (t1, v1) in zip(PROFILE, PROFILE[1:]):
            if t0 <= t <= t1:
                return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        return PROFILE[-1][1]

    def cat_of(v):
        return 0 if v <= 50 else 1 if v <= 100 else 2 if v <= 150 else 3

    spans, t = [], 0.0            # (category, start %, end %) covering 0..100
    while t < 100:
        c = cat_of(aqi_at(t + 0.025))
        if spans and spans[-1][0] == c:
            spans[-1][2] = t + 0.05
        else:
            spans.append([c, t, t + 0.05])
        t += 0.05
    spans[-1][2] = 100.0

    def kf(name, fn):
        body = "".join(f"{p0:.2f}%{{{fn(c, True)}}}{(p1 - 0.01 if p1 < 100 else 100):.2f}%{{{fn(c, True)}}}" for c, p0, p1 in spans)
        return f"@keyframes {name}{{{body}}}"

    ring_kf = kf("ringc", lambda c, _: f"border-color:{CAT_COL[c]}")
    label_kf = "".join(kf(f"lab{k}", lambda c, _, k=k: f"opacity:{1 if c == k else 0}") for k in range(4))
    count_kf = "@keyframes aqicount{" + "".join(f"{t0}%{{--aqi:{v}}}" for t0, v in PROFILE) + "}"
    smog_kf = "@keyframes smog{" + "".join(f"{t0}%{{opacity:{(v - 25) / 160 * 0.8:.2f}}}" for t0, v in PROFILE) + "}"
    label_css = "".join(f".aqi-meter .cats i:nth-child({k + 1}){{animation: lab{k} {CYCLE}s linear infinite;}}" for k in range(4))

    # city skyline (SVG) with three chimneys; the smoke is drawn with CSS above it
    W, H, VH = 1440, 260, 26
    back = []
    x = 0
    while x < W:
        w, h = rnd.randint(50, 110), rnd.randint(70, 170)
        back.append(f'<rect x="{x}" y="{H - h}" width="{w}" height="{h}"/>')
        x += w + rnd.randint(0, 10)
    front, wins, tops, x = [], [], [], 0
    while x < W:
        w, h = rnd.randint(40, 90), rnd.randint(50, 150)
        front.append(f'<rect x="{x}" y="{H - h}" width="{w}" height="{h}"/>')
        tops.append((x, w, H - h))
        for _ in range(rnd.randint(3, 8)):
            wins.append(f'<rect x="{x + rnd.randint(5, max(6, w - 12))}" y="{H - h + rnd.randint(8, max(9, h - 14))}" width="5" height="7" fill="#fde68a" opacity=".55"/>')
        x += w + rnd.randint(0, 6)
    chim, puffs = "", ""
    for frac in (0.14, 0.42, 0.71):
        bx, bw, by = min(tops, key=lambda tp: abs(tp[0] + tp[1] / 2 - frac * W))
        cx, cy = bx + bw / 2, by - 95
        chim += f'<rect x="{cx - 7:.0f}" y="{cy:.0f}" width="14" height="95" fill="#475569"/><rect x="{cx - 7:.0f}" y="{cy + 12:.0f}" width="14" height="10" fill="#ef4444"/>'
        for k in range(5):
            puffs += (f'<i class="puff" style="left:{cx / W * 100:.2f}%; bottom:{(H - cy) / H * VH:.2f}vh; animation-duration:{rnd.uniform(9, 13):.1f}s; '
                      f'animation-delay:-{k * 2.3 + rnd.uniform(0, 1):.1f}s"></i>')
    city = (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none"><g fill="#94a3b8" opacity=".55">{"".join(back)}</g><g fill="#1e293b">{"".join(front)}</g>{chim}{"".join(wins)}</svg>')

    sizes = [rnd.uniform(3, 8) for _ in range(60)]
    cols_p = ["rgba(100,116,139,.6)", "rgba(168,162,158,.65)", "rgba(245,158,11,.5)", "rgba(120,113,108,.55)"]
    dots = "".join(f'<i class="pm" style="left:{rnd.uniform(0, 100):.1f}%; bottom:{rnd.uniform(20, 70):.1f}%; width:{w:.1f}px; height:{w:.1f}px; background:{rnd.choice(cols_p)}; '
                   f'animation-duration:{rnd.uniform(14, 30):.1f}s; animation-delay:-{rnd.uniform(0, 30):.1f}s"></i>' for w in sizes)
    winds = "".join(f'<i class="wind" style="top:{10 + k * 13}%; width:{rnd.uniform(14, 28):.0f}vw; animation-duration:{rnd.uniform(7, 12):.1f}s; animation-delay:-{rnd.uniform(0, 12):.1f}s"></i>' for k in range(6))
    cat_names = [T("Good", "Yaxşı"), T("Moderate", "Orta"), T("Sensitive groups", "Həssas qruplar"), T("Unhealthy", "Zərərli")]
    meter = (f'<div class="aqi-meter"><div class="ring"><small>US AQI</small><b class="aqi-num"></b><span class="cats">{"".join(f"<i>{n}</i>" for n in cat_names)}</span></div>'
             f'<div class="pmtag">PM2.5 · PM10 · O₃</div></div>')
    legend = "".join(f'<i style="background:{c}">{r}</i>' for c, r in zip(["#a8e05f", "#fdd64b", "#ff9b57", "#fe6a69", "#a97abc", "#a87383"], ["0-50", "51-100", "101-150", "151-200", "201-300", "301+"]))

    st.markdown("""
    <style>
    @property --aqi {syntax: '<integer>'; initial-value: 25; inherits: false;}
    [data-testid="stMainBlockContainer"] {position: relative; z-index: 1;}
    .air-bg {position: fixed; inset: 0; z-index: -1; overflow: hidden; pointer-events: none; background: linear-gradient(180deg, #60a5fa 0%, #bfdbfe 55%, #eff6ff 100%);}
    .air-bg .smog {position: absolute; inset: 0; background: linear-gradient(180deg, #9c8466 0%, #c49a6c 55%, #e2c08f 100%); opacity: 0; animation: smog %CYCLE%s linear infinite;}
    .air-bg .city {position: absolute; left: 0; right: 0; bottom: 0; height: %VH%vh;}
    .air-bg .city svg {width: 100%; height: 100%; display: block;}
    .air-bg .puff {position: absolute; width: 38px; height: 38px; margin-left: -19px; border-radius: 50%; background: rgba(71,85,105,.75); opacity: 0; animation: puff 11s linear infinite;}
    @keyframes puff {0% {transform: translate(0, 0) scale(.4); opacity: 0;} 12% {opacity: .7;} 100% {transform: translate(9vw, -30vh) scale(3.6); opacity: 0;}}
    .air-bg .wind {position: absolute; left: -32vw; height: 2px; border-radius: 2px; background: linear-gradient(90deg, transparent, rgba(255,255,255,.8), transparent); animation: blow 10s linear infinite;}
    @keyframes blow {from {transform: translateX(0);} to {transform: translateX(160vw);}}
    .air-bg .pm {position: absolute; border-radius: 50%; opacity: 0; animation: floaty linear infinite;}
    @keyframes floaty {0% {transform: translate(0, 0); opacity: 0;} 10% {opacity: .9;} 90% {opacity: .9;} 100% {transform: translate(26vw, -30vh); opacity: 0;}}
    .aqi-meter {position: absolute; right: 13vw; top: 20vh; text-align: center;}
    .aqi-meter .ring {width: 218px; height: 218px; border-radius: 50%; border: 14px solid #a8e05f; background: rgba(255,255,255,.62); box-sizing: border-box; display: flex; flex-direction: column;
        align-items: center; justify-content: center; position: relative; animation: ringc %CYCLE%s linear infinite; box-shadow: 0 14px 36px rgba(15,23,42,.18);}
    .aqi-meter .ring small {font-size: .8rem; font-weight: 700; color: #475569; letter-spacing: .08em;}
    .aqi-meter .aqi-num {font-size: 4.2rem; line-height: 1; color: #1b2a49; animation: aqicount %CYCLE%s linear infinite; counter-reset: aqi var(--aqi);}
    .aqi-meter .aqi-num::after {content: counter(aqi);}
    .aqi-meter .cats {position: relative; height: 1.4em; width: 100%; margin-top: 6px;}
    .aqi-meter .cats i {position: absolute; left: 0; right: 0; opacity: 0; font-style: normal; font-weight: 700; font-size: .85rem; color: #1b2a49;}
    .aqi-meter .pmtag {margin-top: 14px; font-weight: 700; font-size: .85rem; color: #1b2a49; background: rgba(255,255,255,.7); border-radius: 999px; padding: 4px 14px; display: inline-block;}
    %KF%
    @media (max-width: 900px) {.aqi-meter {display: none;}}
    @media (prefers-reduced-motion: reduce) {.air-bg * {animation: none !important;}}
    .land-title {margin-top: 12vh; font-size: clamp(2.3rem, 6vw, 4.2rem); font-weight: 800; color: #0f2a52; line-height: 1.05;}
    .land-title small {display: block; max-width: 620px; margin-top: 14px; font-size: clamp(1rem, 2vw, 1.3rem); font-weight: 500; color: #1e3a5f; line-height: 1.4;}
    .aqi-legend {display: flex; max-width: 560px; margin-top: 22px; border-radius: 10px; overflow: hidden; font-size: .78rem; font-weight: 700; text-align: center;}
    .aqi-legend i {flex: 1; padding: 7px 2px; font-style: normal; color: #222;}
    [data-testid="stHorizontalBlock"]:has(.stButton) {position: fixed; right: 36px; bottom: 32px; width: auto !important; max-width: 94vw; gap: 14px; z-index: 5; flex-wrap: wrap; justify-content: flex-end;}
    [data-testid="stHorizontalBlock"]:has(.stButton) > [data-testid="stColumn"] {width: auto !important; flex: 0 0 auto !important; min-width: 0 !important;}
    [data-testid="stHorizontalBlock"]:has(.stButton) button {min-height: 72px; min-width: 240px; padding: 10px 22px; border: none; border-radius: 18px; color: #fff; box-shadow: 0 10px 24px rgba(15,23,42,.35); transition: transform .2s ease;}
    [data-testid="stHorizontalBlock"]:has(.stButton) button p {font-size: 1rem; font-weight: 700; line-height: 1.3; color: #fff !important; margin: 0;}
    [data-testid="stHorizontalBlock"]:has(.stButton) button:hover {transform: translateY(-3px);}
    [data-testid="stHorizontalBlock"]:has(.stButton) > [data-testid="stColumn"]:nth-child(1) button {background: linear-gradient(135deg, #0d9488, #2563eb);}
    [data-testid="stHorizontalBlock"]:has(.stButton) > [data-testid="stColumn"]:nth-child(2) button {background: linear-gradient(135deg, #7c3aed, #db2777);}
    </style>
    """.replace("%CYCLE%", str(CYCLE)).replace("%VH%", str(VH)).replace("%KF%", ring_kf + label_kf + count_kf + smog_kf + label_css), unsafe_allow_html=True)
    st.markdown(f'<div class="air-bg"><div class="smog"></div>{winds}{dots}<div class="city">{city}</div>{puffs}{meter}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="land-title">{T("Air quality", "Hava keyfiyyəti")}<small>{T("Beijing PM2.5 forecast and the live air quality of the world", "Pekin PM2.5 proqnozu və dünyanın canlı hava keyfiyyəti")}</small></div>'
                f'<div class="aqi-legend">{legend}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button(T("📍 Beijing\n\nPM2.5 forecast project", "📍 Pekin\n\nPM2.5 proqnoz layihəsi"), key="go_project"):
        st.session_state.section = "project"
        st.rerun()
    if c2.button(T("🌍 Air quality\n\nlive, worldwide", "🌍 Hava keyfiyyəti\n\ncanlı, dünya üzrə"), key="go_world"):
        st.session_state.section = "world"
        st.rerun()
    st.stop()

bk, ttl = st.columns([1, 6])
if bk.button(T("← Home", "← Ana ekran")):
    st.session_state.section = None
    st.rerun()
ttl.markdown('<div class="sect">' + (T("Beijing PM2.5 forecast project", "Pekin PM2.5 proqnoz layihəsi") if sec == "project"
                                     else T("World view (bonus)", "Dünya görüntüsü (bonus)")) + "</div>", unsafe_allow_html=True)
page = st.radio(T("Page", "Səhifə"), SECTIONS[sec], key=sec, format_func=page_label, horizontal=True, label_visibility="collapsed")

# ---------------- HOME ----------------
if page == HOME:
    st.markdown('<div class="hero"><h1>Beijing air quality: PM2.5 forecast dashboard</h1>'
                '<p>12 stations · UCI Beijing Multi-Site · test period: March 2016 – February 2017</p></div>', unsafe_allow_html=True)

    mae_m, mae_p = data["model_err"].mean(), data["persist_err"].mean()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Stations", int(data["station"].nunique()))
    k2.metric("Test days", int(data["date"].nunique()))
    k3.metric("Model MAE", f"{mae_m:.1f} µg/m³", f"{mae_m - mae_p:+.1f} vs baseline", delta_color="inverse")
    k4.metric("80% interval coverage", pct(MT["interval"]["test_after"]))
    k5.metric("Avg. interval width", f"{MT['interval']['width']:.0f} µg/m³")

    tab_o, tab_m, tab_a = st.tabs([T("Overview", "Ümumi baxış"), T("Station map", "Stansiya xəritəsi"), T("Animation", "Animasiya")])
    with tab_o:
        st.subheader("City overview")
        days = sorted(data["date"].dt.date.unique())
        dm = data.groupby(data["date"].dt.date)["model_err"].mean()
        typical_day = (dm - dm.median()).abs().idxmin()      # start on a typical day: error closest to the median day
        day = st.select_slider("Select a day (the forecast is for the next day)", options=days, value=typical_day, key="home_day")
        today = data[data["date"].dt.date == day].sort_values("forecast")
        when = f"{pd.Timestamp(day) + pd.Timedelta(days=1):%d %b %Y}"
        n_bad = int((today["forecast"] > 55.4).sum())
        if n_bad == 0:
            st.success(f"{when}: no station is forecast to reach 'Unhealthy' or worse.")
        elif n_bad < len(today) / 2:
            st.warning(f"{when}: {n_bad}/{len(today)} stations are forecast to reach 'Unhealthy' or worse.")
        else:
            st.error(f"{when}: {n_bad}/{len(today)} stations are forecast to reach 'Unhealthy' or worse.")
        fig = station_chart(today)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Bar colour = forecast category (EPA). The line is the 80% interval, the black diamond is the actual value.")

        peak = data[data["y"] > 200]
        st.subheader("Key findings")
        st.markdown(f"- **Beats the baseline:** the model reduces the mean absolute error by {1 - mae_m / mae_p:.0%} compared with persistence.\n"
                    f"- **Uncertainty:** the 80% interval covers {pct(MT['interval']['test_after'])} of the actual values (target: 80%).\n"
                    f"- **Main weakness is peak days:** on the {len(peak)} station-days where actual PM2.5 was above 200 µg/m³, "
                    f"the model forecasts {peak['forecast'].mean():.0f} on average (actual average {peak['y'].mean():.0f}).")
    with tab_m:
        wind_on = st.checkbox(T("Wind arrows", "Külək oxları"), value=True, key="map_wind")
        dm2 = data.groupby(data["date"].dt.date)["model_err"].mean()
        typ2 = (dm2 - dm2.median()).abs().idxmin()
        mday = st.select_slider(T("Day the forecast is issued (the forecast is for the next day)", "Proqnozun verildiyi gün (proqnoz növbəti gün üçündür)"),
                                options=sorted(data["date"].dt.date.unique()), value=typ2, key="map_day")
        bpts = beijing_points(data[data["date"].dt.date == mday])
        mleft, mright = st.columns([1, 2.4])
        with mleft:
            msel = st.selectbox(T("Station", "Stansiya"), [q["name"] for q in bpts], key="map_station")
            bp = next(q for q in bpts if q["name"] == msel)
            br = bp["row"]
            st.markdown(f"#### {msel}, Beijing")
            st.caption(T("Forecast for ", "Proqnoz tarixi: ") + f"{pd.Timestamp(mday) + pd.Timedelta(days=1):%d %b %Y}")
            st.markdown(aqi_card(f"{bp['value']:.0f}", "PM2.5 forecast", bp["idx"], "PM2.5", f"80%: {max(br['lower'], 0):.0f}–{br['upper']:.0f} µg/m³"),
                        unsafe_allow_html=True)
            st.markdown(wx_box([("🎯 " + T("Actual (next day)", "Faktiki (sabah)"), f"{br['y']:.0f} µg/m³"), ("🌡️ " + T("Temperature", "Temperatur"), f"{br['TEMP']:.0f} °C"),
                                ("💧 " + T("Dew point", "Şeh nöqtəsi"), f"{br['DEWP']:.0f} °C"), ("🌬️ " + T("Wind", "Külək"), f"{br['WSPM']:.1f} m/s from {compass(bp['wd'])}"),
                                ("⏲️ " + T("Pressure", "Təzyiq"), f"{br['PRES']:.0f} hPa")]), unsafe_allow_html=True)
        with mright:
            show_fig(make_map(bpts, msel, (40.1, 116.42), 8.3, 44, (0.10, 0.04) if wind_on else None))
        st.markdown(legend_strip(), unsafe_allow_html=True)
        st.caption(T("Colours follow the US EPA PM2.5 categories (µg/m³): 0-9, 9-35, 35-55, 55-125, 125-225, 225+. Circle number = forecast PM2.5. Station positions are approximate.",
                     "Rənglər US EPA PM2.5 kateqoriyalarına uyğundur (µg/m³): 0-9, 9-35, 35-55, 55-125, 125-225, 225+. Dairədəki rəqəm = proqnoz PM2.5. Stansiya mövqeləri təxminidir."))
    with tab_a:
        st.caption(T("Each frame is one day (March 2016 – February 2017): next-day forecast for the 12 stations with the 80% interval and the actual value.",
                     "Hər kadr bir gündür (Mart 2016 – Fevral 2017): 12 stansiya üçün növbəti gün proqnozu, 80% interval və faktiki dəyər."))
        if os.path.exists(P("demo_video.mp4")):
            st.video(P("demo_video.mp4"))
            st.caption(T("During peak periods (for example December 2016) the actual values are far above the forecast: the model misses sharp peaks.",
                         "Pik dövrlərdə (məsələn, Dekabr 2016) faktiki dəyərlər proqnozdan xeyli yuxarıdır: model kəskin pikləri qaçırır."))
        else:
            st.info(T("demo_video.mp4 was not found next to app.py.", "demo_video.mp4 faylı app.py ilə eyni qovluqda tapılmadı."))

# ---------------- DATA & PREPROCESSING ----------------
elif page == DATA:
    import plotly.express as px
    st.title(T("Data and preprocessing", "Data və preprocessing"))
    st.subheader(T("Source and target", "Mənbə və hədəf"))
    st.markdown(T(
        "- **Source:** UCI *Beijing Multi-Site Air Quality*: hourly data from 12 national monitoring stations in Beijing, March 2013 – February 2017. Licence: CC BY 4.0.\n"
        "- **Task:** on day *D*, forecast the daily PM2.5 of day *D+1* (column `y`) with an 80% interval.\n"
        "- **Unit of analysis:** one row = one station on one day.",
        "- **Mənbə:** UCI *Beijing Multi-Site Air Quality*: Pekində 12 milli monitorinq stansiyasından saatlıq data, Mart 2013 – Fevral 2017. Lisenziya: CC BY 4.0.\n"
        "- **Tapşırıq:** *D* günündə *D+1* günü üçün gündəlik PM2.5-i (`y` sütunu) 80% intervalla proqnozlaşdırmaq.\n"
        "- **Analiz vahidi:** bir sətir = bir stansiyanın bir günü."))
    st.subheader(T("Raw columns of the original dataset", "Orijinal datasetin xam sütunları"))
    raw = [("year, month, day, hour", T("Time of the hourly record", "Saatlıq qeydin vaxtı"), ""),
           ("PM2.5, PM10, SO2, NO2, CO, O3", T("Pollutant concentrations", "Çirkləndirici qatılıqları"), "µg/m³"),
           ("TEMP", T("Temperature", "Temperatur"), "°C"), ("PRES", T("Pressure", "Təzyiq"), "hPa"), ("DEWP", T("Dew point temperature", "Şeh nöqtəsi temperaturu"), "°C"),
           ("RAIN", T("Precipitation", "Yağıntı"), "mm"), ("wd", T("Wind direction", "Küləyin istiqaməti"), ""), ("WSPM", T("Wind speed", "Küləyin sürəti"), "m/s"),
           ("station", T("Monitoring site name", "Monitorinq stansiyasının adı"), "")]
    st.dataframe(pd.DataFrame(raw, columns=[T("Column", "Sütun"), T("Meaning", "Mənası"), T("Unit", "Vahid")]), hide_index=True)
    st.subheader(T("Data dictionary of the model table (test period)", "Model cədvəlinin data lüğəti (test dövrü)"))
    DESC = {"date": T("Day on which the forecast is issued (D)", "Proqnozun verildiyi gün (D)"), "station": T("Station name", "Stansiya adı"),
            "y": T("Target: PM2.5 of the next day (D+1), µg/m³", "Hədəf: növbəti günün (D+1) PM2.5-i, µg/m³"),
            "PM2.5": T("Daily PM2.5 on day D, µg/m³", "D günü üçün gündəlik PM2.5, µg/m³"), "TEMP": T("Temperature on day D, °C", "D günü temperaturu, °C"),
            "DEWP": T("Dew point on day D, °C", "D günü şeh nöqtəsi, °C"), "PRES": T("Pressure on day D, hPa", "D günü təzyiqi, hPa"),
            "WSPM": T("Wind speed on day D, m/s", "D günü küləyin sürəti, m/s"), "wd_sin": T("Sine of the wind direction", "Külək istiqamətinin sinusu"),
            "wd_cos": T("Cosine of the wind direction", "Külək istiqamətinin kosinusu")}
    cols_all = [c for c in ["date", "station"] if c in data.columns] + [c for c in M["feats"] if c not in ("date", "station")] + ["y"]
    rows_d = []
    for c in cols_all:
        s_ = data[c]
        num = pd.api.types.is_numeric_dtype(s_)
        rows_d.append({T("Column", "Sütun"): c, T("Description", "İzah"): DESC.get(c, ""), T("Missing", "Boş"): int(s_.isna().sum()),
                       "min": round(float(s_.min()), 2) if num else "", "mean": round(float(s_.mean()), 2) if num else "",
                       "max": round(float(s_.max()), 2) if num else ""})
    st.dataframe(pd.DataFrame(rows_d), hide_index=True)
    st.caption(T("Statistics are computed on the test file. The description column is filled for the base columns only.",
                 "Statistika test faylı üzərində hesablanıb. İzah sütunu yalnız əsas sütunlar üçün doldurulub."))
    st.subheader(T("Missing values", "Boş dəyərlər"))
    st.markdown(T("- The raw dataset has missing values (the UCI page says so).\n"
                  "- Short gaps were filled **from the past only**: forward fill with a limit of 3 hours. Future values are never used to fill a gap.",
                  "- Xam datasetdə boş dəyərlər var (UCI səhifəsində də bu qeyd olunub).\n"
                  "- Qısa boşluqlar **yalnız keçmişdən** doldurulub: 3 saat limitli forward fill. Boşluğu doldurmaq üçün gələcək dəyərlər heç vaxt istifadə olunmur."))
    st.subheader(T("Temporal split", "Zaman üzrə bölgü"))
    tl = pd.DataFrame({"Part": [T("Train", "Öyrətmə"), T("Validation", "Validasiya"), T("Test", "Test")],
                       "start": ["2013-03-01", "2015-03-01", "2016-03-01"], "end": ["2015-02-28", "2016-02-29", "2017-02-28"], "row": ["", "", ""]})
    fig = px.timeline(tl, x_start="start", x_end="end", y="row", color="Part", color_discrete_sequence=["#6366f1", "#f59e0b", "#0d9488"])
    fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="", yaxis_showticklabels=False, legend_title_text="")
    show_fig(fig)
    st.caption(T("Validation and test periods are from the dashboard; train is everything before validation. The data is never shuffled.",
                 "Validasiya və test dövrləri dashboard-dan götürülüb; öyrətmə validasiyadan əvvəlki bütün dövrdür. Data heç vaxt qarışdırılmır."))
    st.subheader(T("Leakage: how we avoid it", "Leakage (sızma): ondan necə qaçırıq"))
    st.markdown(T(
        "- **Target is in the future:** the forecast is made on day *D* and the target is PM2.5 of day *D+1*. The inputs only describe day *D* and earlier.\n"
        "- **Split by time, not at random:** the model is trained on the past and tested on a later year. A random split would let it see neighbouring days of the test days.\n"
        "- **Gaps are filled from the past only** (forward fill), so no future value leaks into an input.\n"
        "- **Honest baselines:** persistence (tomorrow = today) uses exactly the information available on day *D*.\n"
        "- **Known weak spot:** the anomaly evaluation is partly circular, because its reference is built from PM2.5, which is also an input. This is stated on the Limitations page.",
        "- **Hədəf gələcəkdədir:** proqnoz *D* günündə verilir, hədəf isə *D+1* gününün PM2.5-idir. Girişlər yalnız *D* günü və ondan əvvəlkiləri təsvir edir.\n"
        "- **Təsadüfi yox, zamana görə bölgü:** model keçmişdə öyrədilir və sonrakı ildə test olunur. Təsadüfi bölgü modelə test günlərinin qonşu günlərini göstərərdi.\n"
        "- **Boşluqlar yalnız keçmişdən doldurulur** (forward fill), ona görə heç bir giriş gələcək dəyər almır.\n"
        "- **Dürüst baseline:** persistence (sabah = bu gün) məhz *D* günü məlum olan məlumatdan istifadə edir.\n"
        "- **Bilinən zəif nöqtə:** anomaliya qiymətləndirməsi qismən dairəvidir, çünki istinadı PM2.5-dən qurulub, PM2.5 isə həm də giriş kimi istifadə olunur. Bu, Məhdudiyyətlər səhifəsində yazılıb."))

# ---------------- INTERACTIVE EDA ----------------
elif page == EDA:
    st.title(T("Interactive EDA", "İnteraktiv EDA (kəşfiyyat analizi)"))
    st.caption(T("Daily data of the test period (March 2016 – February 2017). The filters update every chart.",
                 "Test dövrünün gündəlik datası (Mart 2016 – Fevral 2017). Filtrlər bütün qrafikləri yeniləyir."))
    all_st = sorted(data["station"].unique())
    f1, f2 = st.columns(2)
    sts = f1.multiselect(T("Stations", "Stansiyalar"), all_st, default=all_st)
    mons = f2.multiselect(T("Months", "Aylar"), list(range(1, 13)), default=list(range(1, 13)), format_func=lambda m: MONTHS[m - 1])
    d = data[data["station"].isin(sts) & data["date"].dt.month.isin(mons)].copy()
    if d.empty:
        st.warning(T("No data for this filter.", "Bu filtr üçün data yoxdur."))
        st.stop()
    d["month"], d["dow"] = d["date"].dt.month, d["date"].dt.dayofweek
    k1, k2, k3 = st.columns(3)
    k1.metric(T("Rows", "Sətir sayı"), f"{len(d):,}")
    k2.metric(T("Mean PM2.5", "Orta PM2.5"), f"{d['PM2.5'].mean():.1f} µg/m³")
    k3.metric(T("Max PM2.5", "Maks PM2.5"), f"{d['PM2.5'].max():.0f} µg/m³")
    t1, t2, t3, t4, t5 = st.tabs([T("Distribution", "Paylanma"), T("Seasonal pattern", "Mövsümi nümunə"), T("Day of week", "Həftənin günü"),
                                  T("Wind rose", "Külək gülü"), T("Correlation", "Korrelyasiya")])
    with t1:
        fig = go.Figure(go.Histogram(x=d["PM2.5"], nbinsx=40, marker_color="#0d9488"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="PM2.5 (µg/m³)", yaxis_title=T("Days", "Gün sayı"))
        show_fig(fig)
        st.dataframe(d.groupby("station")["PM2.5"].agg(["mean", "median", "max"]).round(1))
    with t2:
        mm = d.groupby(["month", "station"])["PM2.5"].mean().unstack()
        mm.index = [MONTHS[i - 1] for i in mm.index]
        st.line_chart(mm)
        st.caption(T("Mean PM2.5 by month, one line per station.", "Aylar üzrə orta PM2.5, hər stansiya üçün bir xətt."))
    with t3:
        ww = d.groupby("dow")["PM2.5"].mean()
        ww.index = [DAYS[i] for i in ww.index]
        st.bar_chart(ww)
        st.caption(T("Mean PM2.5 by day of week.", "Həftənin günlərinə görə orta PM2.5."))
    with t4:
        wd = np.degrees(np.arctan2(d["wd_sin"], d["wd_cos"])) % 360
        si = (((wd + 11.25) // 22.5) % 16).astype(int)
        g = d.groupby(si)["PM2.5"].mean().reindex(range(16))
        fr = (si.value_counts(normalize=True).reindex(range(16)).fillna(0) * 100)
        theta = [i * 22.5 for i in range(16)]
        polar = dict(angularaxis=dict(direction="clockwise", rotation=90, tickvals=theta, ticktext=DIRS16))
        w1, w2 = st.columns(2)
        f_a = go.Figure(go.Barpolar(r=g.values, theta=theta, marker_color="#6366f1"))
        f_a.update_layout(polar=polar, height=430, margin=dict(l=30, r=30, t=40, b=20), title=T("Mean PM2.5 by wind direction", "Külək istiqamətinə görə orta PM2.5"))
        f_b = go.Figure(go.Barpolar(r=fr.values, theta=theta, marker_color="#14b8a6"))
        f_b.update_layout(polar=polar, height=430, margin=dict(l=30, r=30, t=40, b=20), title=T("How often the wind blows from each direction (%)", "Küləyin hər istiqamətdən əsmə tezliyi (%)"))
        with w1:
            show_fig(f_a)
        with w2:
            show_fig(f_b)
        st.caption(T("Direction = where the wind comes from.", "İstiqamət = küləyin əsdiyi tərəf."))
    with t5:
        names_c = {"PM2.5": "PM2.5", "y": T("PM2.5 next day", "PM2.5 sabah"), "TEMP": "TEMP", "DEWP": "DEWP", "PRES": "PRES", "WSPM": "WSPM"}
        cols = [c for c in names_c if c in d.columns]
        cm = d[cols].corr()
        lab = [names_c[c] for c in cols]
        fig = go.Figure(go.Heatmap(z=cm.values, x=lab, y=lab, zmin=-1, zmax=1, colorscale="RdBu_r", text=cm.round(2).values, texttemplate="%{text}"))
        fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), yaxis_autorange="reversed")
        show_fig(fig)
        st.caption(T("Pearson correlation. Correlation is not cause and effect.", "Pearson korrelyasiyası. Korrelyasiya səbəb-nəticə demək deyil."))

# ---------------- FORECAST (forecast / why / what-if) ----------------
elif page == FC:
    st.title(T("Beijing: next-day PM2.5 forecast", "Pekin: növbəti gün PM2.5 proqnozu"))
    tab_f, tab_w, tab_i = st.tabs([T("Next-day forecast", "Növbəti gün proqnozu"), T("Why this forecast?", "Niyə bu proqnoz?"), T("What-if scenario", "Ssenari (what-if)")])
    with tab_f:
        st.caption("UCI Beijing Multi-Site data (2013-2017). Test period: March 2016 – February 2017.")

        station = st.selectbox("Station", sorted(data["station"].unique()))
        sub = data[data["station"] == station].reset_index(drop=True)
        opts = list(sub["date"].dt.date)
        cand = sub.iloc[30:]                                  # skip the first month so the 60-day history is filled
        typical = (cand["model_err"] - cand["model_err"].median()).abs().idxmin()   # start on a typical day of this station
        day = st.select_slider("Day", options=opts, value=sub.loc[typical, "date"].date())
        row = sub[sub["date"].dt.date == day].iloc[0]

        left, right = st.columns([1.1, 1])
        with left:
            show_gauge(row["forecast"], row["lower"], row["upper"])
            st.caption("Coloured arc = EPA categories, grey arc = 80% interval. The scale is non-linear so the low categories stay visible.")
        with right:
            st.markdown(badge(row["forecast"]), unsafe_allow_html=True)
            st.metric("Forecast (next day)", f"{row['forecast']:.0f} µg/m³")
            st.metric("80% interval", f"{max(row['lower'], 0):.0f} - {row['upper']:.0f}")
            st.metric("Actual (next day)", f"{row['y']:.0f}")
            st.caption(f"Categories covered by the interval: {cat_name(max(row['lower'], 0))} → {cat_name(row['upper'])}")

        t = pd.Timestamp(day)
        w = sub[(sub["date"] > t - pd.Timedelta(days=60)) & (sub["date"] <= t)]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.fill_between(w["date"], w["lower"].clip(lower=0), w["upper"], alpha=0.25, color="#0d9488", label="80% interval")
        ax.plot(w["date"], w["y"], color="#ef4444", lw=2.4, label="Actual (next day)")
        ax.plot(w["date"], w["forecast"], color="#1d4ed8", lw=2.4, label="Forecast")
        ax.set_xlabel("Day the forecast was issued")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend()
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)
        inside = ((sub["y"] >= sub["lower"]) & (sub["y"] <= sub["upper"])).mean()
        st.write(f"Share of days inside the interval (this station, test period): {inside:.0%}")
    with tab_w:
        st.caption(T("Each input is replaced by its typical (median) value, one at a time, and we see how the forecast changes. "
                     "This shows how the model behaves, not cause and effect.",
                     "Hər giriş bir-bir tipik (median) dəyərlə əvəz olunur və proqnozun necə dəyişdiyinə baxırıq. "
                     "Bu, modelin davranışını göstərir, səbəb-nəticəni yox."))
        station = st.selectbox(T("Station", "Stansiya"), sorted(data["station"].unique()), key="why_s")
        sub = data[data["station"] == station].reset_index(drop=True)
        day = st.select_slider(T("Day", "Gün"), options=list(sub["date"].dt.date), key="why_d")
        row = sub[sub["date"].dt.date == day].iloc[[0]]
        X = row[M["feats"]]
        base_pred = float(M["mid"].predict(X)[0])
        ref = data[M["feats"]].median()
        typical = float(M["mid"].predict(pd.DataFrame([ref]))[0])
        contrib = {}
        for f in M["feats"]:
            X2 = X.copy()
            X2[f] = ref[f]
            contrib[f] = base_pred - float(M["mid"].predict(X2)[0])
        s = pd.Series(contrib)
        s = s.reindex(s.abs().sort_values(ascending=False).index).head(12)
        m1, m2, m3 = st.columns(3)
        m1.metric(T("Forecast (next day)", "Proqnoz (sabah)"), f"{base_pred:.0f} µg/m³")
        m2.metric(T("Forecast if all inputs were typical", "Bütün girişlər tipik olsaydı"), f"{typical:.0f} µg/m³")
        m3.metric(T("Actual (next day)", "Faktiki (sabah)"), f"{row['y'].iloc[0]:.0f} µg/m³")
        rev = s[::-1]
        fig = go.Figure(go.Bar(x=rev.values, y=list(rev.index), orientation="h", marker_color=["#ef4444" if v > 0 else "#0d9488" for v in rev.values],
                               text=[f"{v:+.1f}" for v in rev.values], textposition="outside"))
        fig.update_layout(height=470, margin=dict(l=0, r=30, t=10, b=0), xaxis_title=T("Effect on the forecast (µg/m³)", "Proqnoza təsiri (µg/m³)"))
        show_fig(fig)
        st.caption(T("Red = this input pushes the forecast up compared with a typical value. Teal = pushes it down.",
                     "Qırmızı = bu giriş proqnozu tipik dəyərə nisbətən qaldırır. Yaşıl-mavi = endirir."))
        st.dataframe(pd.DataFrame({T("Input", "Giriş"): s.index, T("This day", "Bu gün"): [row[f].iloc[0] for f in s.index],
                                   T("Typical (median)", "Tipik (median)"): [ref[f] for f in s.index],
                                   T("Effect (µg/m³)", "Təsir (µg/m³)"): s.values}).round(2), hide_index=True)
        st.caption(T("Changing one input at a time ignores interactions between inputs, so this is an approximation.",
                     "Hər dəfə bir girişi dəyişmək girişlər arasındakı qarşılıqlı təsiri nəzərə almır, ona görə bu təxmini izahdır."))
        st.subheader(T("Which inputs matter most overall", "Ümumilikdə hansı girişlər daha vacibdir"))
        imp = getattr(M["mid"], "feature_importances_", None)
        if imp is None:
            st.info(T("This model does not expose feature importances.", "Bu model xüsusiyyət əhəmiyyətini göstərmir."))
        else:
            si = pd.Series(imp, index=M["feats"]).sort_values().tail(12)
            fi = go.Figure(go.Bar(x=si.values, y=list(si.index), orientation="h", marker_color="#6366f1"))
            fi.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=T("Importance (sums to 1 over all inputs)", "Əhəmiyyət (bütün girişlər üzrə cəmi 1)"))
            show_fig(fi)
            st.caption(T("Impurity-based importance of the median model. It can favour inputs with many distinct values, so read it together with the day-level explanation above.",
                         "Median modelin impurity əsaslı əhəmiyyəti. Çox fərqli dəyəri olan girişləri üstün tuta bilər, ona görə yuxarıdakı gün səviyyəli izahla birlikdə oxu."))
    with tab_i:
        st.caption("The model learns associations, it does not prove cause and effect. The results only show how the model behaves.")
        station = st.selectbox("Station", sorted(data["station"].unique()), key="s2")
        sub = data[data["station"] == station]
        day = st.select_slider("Day", options=list(sub["date"].dt.date), key="d2")
        base = sub[sub["date"].dt.date == day].iloc[[0]].copy()

        pm0, wind0, temp0 = int(base["PM2.5"].iloc[0]), float(round(base["WSPM"].iloc[0], 1)), float(round(base["TEMP"].iloc[0], 1))
        pm_now = st.slider("Today's PM2.5 (µg/m³)", 0, max(500, pm0), pm0)
        wind = st.slider("Wind speed (m/s)", 0.0, max(10.0, wind0), wind0, 0.1)
        temp = st.slider("Temperature (°C)", min(-20.0, temp0), max(40.0, temp0), temp0, 0.5)

        mod = base.copy()
        mod["PM2.5"], mod["WSPM"], mod["TEMP"] = pm_now, wind, temp

        def pred(r):
            X = r[M["feats"]]
            return M["lo"].predict(X)[0] - M["shift"], M["mid"].predict(X)[0], M["hi"].predict(X)[0] + M["shift"]

        (lo0, mid0, hi0), (lo1, mid1, hi1) = pred(base), pred(mod)

        c1, c2 = st.columns(2)
        c1.metric("Original forecast", f"{mid0:.0f} µg/m³", help=f"80% interval: {max(lo0, 0):.0f} - {hi0:.0f}")
        c2.metric("Modified forecast", f"{mid1:.0f} µg/m³", f"{mid1 - mid0:+.0f}", help=f"80% interval: {max(lo1, 0):.0f} - {hi1:.0f}")
        st.markdown(f"Modified 80% interval: **{max(lo1, 0):.0f} - {hi1:.0f}** &nbsp; {badge(mid1)}", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            st.caption("Original")
            show_gauge(mid0, lo0, hi0)
        with g2:
            st.caption("Modified")
            show_gauge(mid1, lo1, hi1)
        st.caption("Other inputs (for example the 7-day history) stay fixed, so this is a simplified demonstration.")

# ---------------- MODEL COMPARISON (saved metrics / live playground) ----------------
elif page == CMP:
    st.title(T("Model comparison", "Model müqayisəsi"))
    tab_c, tab_p = st.tabs([T("Saved metrics (validation and test)", "Saxlanmış metriklər (validasiya və test)"), T("Live playground", "Canlı meydança")])
    with tab_c:
        st.caption("The numbers are read from metrics.json, which is saved automatically from the notebook (target: next-day daily PM2.5, µg/m³).")

        LABELS = {"Persistence (sabah = bu gün)": "Persistence (tomorrow = today)", "Mövsümi orta": "Seasonal mean",
                  "Quantile median (dashboard modeli)": "Quantile median (dashboard model)"}

        def show(tab):
            df = pd.DataFrame(tab).T.rename(index=LABELS).rename_axis("Model")
            st.table(df.style.highlight_min(axis=0, props="background-color: rgba(46,204,113,0.35)").format("{:.2f}"))

        st.subheader("Validation (March 2015 – February 2016)")
        show(MT["val"])
        st.subheader("Test (March 2016 – February 2017)")
        show(MT["test"])
        st.caption("Green = lowest error in each column.")

        base_key = "Persistence (sabah = bu gün)"
        gv = 1 - MT["val"]["Gradient Boosting"]["MAE"] / MT["val"][base_key]["MAE"]
        gt = 1 - MT["test"]["Gradient Boosting"]["MAE"] / MT["test"][base_key]["MAE"]
        st.write(f"Gradient Boosting beats persistence by about {gv:.0%} (MAE) on validation and {gt:.0%} on test.")

        iv = MT["interval"]
        st.subheader("Uncertainty (80% interval)")
        st.table(pd.DataFrame({"Metric": ["Coverage before calibration (validation)", "Coverage before calibration (test)",
                                          "Coverage after calibration (test)", "Average interval width"],
                               "Value": [pct(iv["val_before"]), pct(iv["test_before"]), pct(iv["test_after"]), f"{iv['width']:.0f} µg/m³"]}).set_index("Metric"))

        st.subheader("Additional checks")
        us, an, fs = MT["unseen"], MT["anomaly"], MT["feature_selection"]
        st.markdown(f"- **Unseen stations** ({', '.join(us['stations'])}): persistence MAE {us['persistence']:.1f}, model MAE {us['model']:.2f}.\n"
                    f"- **Anomaly detection (Isolation Forest):** for the top 5% days, precision {an['precision']:.2f}, recall {an['recall']:.2f} (partly circular evaluation).\n"
                    f"- **Feature selection (Ridge, validation MAE):** 4 features {fs['4']:.2f}; 8 features {fs['8']:.2f}; all features {fs['hamısı']:.2f}.")

        for f, cap in [("eda1.png", "EDA charts"), ("eda2.png", "Correlation")]:
            if os.path.exists(P(f)):
                st.image(P(f), caption=cap)
    with tab_p:
        st.caption(T("Pick models, stations, a date range and a metric. The comparison updates live.",
                     "Model, stansiya, tarix aralığı və metrik seç. Müqayisə canlı yenilənir."))
        all_st = sorted(data["station"].unique())
        MODELS = {"dash": T("Dashboard model (quantile GB)", "Dashboard modeli (kvantil GB)"),
                  "pers": T("Persistence (tomorrow = today)", "Persistence (sabah = bu gün)"),
                  "seas": T("Seasonal mean (monthly mean of the target)", "Mövsümi orta (hədəfin aylıq ortası)")}
        c1, c2 = st.columns(2)
        sts = c1.multiselect(T("Stations", "Stansiyalar"), all_st, default=all_st)
        dmin, dmax = data["date"].min().date(), data["date"].max().date()
        rng = c2.date_input(T("Date range", "Tarix aralığı"), (dmin, dmax), min_value=dmin, max_value=dmax)
        c3, c4 = st.columns(2)
        mods = c3.multiselect(T("Models", "Modellər"), list(MODELS), default=["dash", "pers"], format_func=MODELS.get)
        metric = c4.selectbox(T("Metric", "Metrik"), ["MAE", "RMSE", "Bias", "R²", "Category match %"])
        if len(rng) != 2 or not mods or not sts:
            st.info(T("Select a start and end date, at least one model and one station.", "Başlanğıc və son tarix, ən azı bir model və bir stansiya seç."))
            st.stop()
        seas_all = data.groupby(["station", data["date"].dt.month])["y"].transform("mean")
        mask = data["station"].isin(sts) & (data["date"].dt.date >= rng[0]) & (data["date"].dt.date <= rng[1])
        d, seas = data[mask], seas_all[mask]
        if d.empty:
            st.warning(T("No data for this selection.", "Bu seçim üçün data yoxdur."))
            st.stop()
        preds = {"dash": d["forecast"], "pers": d["PM2.5"], "seas": seas}
        res = pd.DataFrame({MODELS[k]: calc_metrics(d["y"], preds[k]) for k in mods}).T
        st.subheader(T("Results", "Nəticələr"))
        st.dataframe(res.style.format("{:.2f}"))
        st.bar_chart(res[metric])
        st.subheader(T(f"{metric} by station", f"Stansiyalar üzrə {metric}"))
        per = {}
        for k in mods:
            per[MODELS[k]] = {s_: calc_metrics(d.loc[d["station"] == s_, "y"], preds[k][d["station"] == s_])[metric] for s_ in sts if (d["station"] == s_).any()}
        st.bar_chart(pd.DataFrame(per))
        st.caption(T("The seasonal mean is computed from the test period itself, so it is optimistic. Lower is better for MAE and RMSE, closer to 0 for Bias, higher for R² and category match.",
                     "Mövsümi orta test dövrünün özündən hesablanır, ona görə optimistdir. MAE və RMSE üçün aşağı, Bias üçün 0-a yaxın, R² və kateqoriya uyğunluğu üçün yüksək yaxşıdır."))

# ---------------- ALERT ANALYSIS ----------------
elif page == ALERT:
    st.title(T("Alert analysis", "Xəbərdarlıq analizi"))
    st.caption(T("Choose a level. How often did the model warn correctly, and how many events did it miss?",
                 "Səviyyə seç. Model neçə dəfə düzgün xəbərdarlıq etdi və neçə hadisəni qaçırdı?"))
    all_st = sorted(data["station"].unique())
    c1, c2, c3 = st.columns(3)
    k = c1.selectbox(T("Alert level (reaching at least)", "Xəbərdarlıq səviyyəsi (ən azı)"), list(range(1, 6)), index=2,
                     format_func=lambda i: f"{NAMES[i]} (> {LIMITS[i - 1]} µg/m³)")
    basis = c2.radio(T("A warning is issued when", "Xəbərdarlıq verilir"), ["fc", "up"],
                     format_func=lambda x: T("the forecast exceeds the level", "proqnoz həddi keçəndə") if x == "fc"
                     else T("the upper end of the 80% interval exceeds it", "80% intervalın yuxarı sərhədi həddi keçəndə"))
    sts = c3.multiselect(T("Stations", "Stansiyalar"), all_st, default=all_st)
    thr = LIMITS[k - 1]
    d = data[data["station"].isin(sts)]
    if d.empty:
        st.warning(T("Select at least one station.", "Ən azı bir stansiya seç."))
        st.stop()
    ev = d["y"] > thr
    if int(ev.sum()) == 0:
        st.info(T("No actual event reached this level in the selection.", "Seçimdə heç bir faktiki hadisə bu səviyyəyə çatmayıb."))
        st.stop()
    al_m = (d["forecast"] if basis == "fc" else d["upper"]) > thr
    al_p = d["PM2.5"] > thr

    def stats(alert):
        tp, fn, fp = int((alert & ev).sum()), int((~alert & ev).sum()), int((alert & ~ev).sum())
        return {T("Real events", "Real hadisələr"): tp + fn, T("Warned correctly", "Düzgün xəbərdarlıq"): tp, T("Missed", "Qaçırılan"): fn,
                T("False alarms", "Yalan xəbərdarlıq"): fp,
                T("Detection rate", "Aşkarlama dərəcəsi"): f"{tp / (tp + fn):.0%}" if tp + fn else "n/a",
                T("False alarm ratio", "Yalan xəbərdarlıq payı"): f"{fp / (tp + fp):.0%}" if tp + fp else "n/a"}

    sm, sp = stats(al_m), stats(al_p)
    keys = list(sm)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(keys[0], sm[keys[0]])
    m2.metric(keys[1], sm[keys[1]])
    m3.metric(keys[2], sm[keys[2]])
    m4.metric(keys[3], sm[keys[3]])
    st.subheader(T("Model vs persistence", "Model və persistence"))
    st.dataframe(pd.DataFrame({T("Model", "Model"): sm, "Persistence": sp}).T)
    st.caption(T("Detection rate = share of real events that were warned about. False alarm ratio = share of warnings with no real event. "
                 "Persistence = warn if today's PM2.5 is above the level.",
                 "Aşkarlama dərəcəsi = xəbərdarlıq edilmiş real hadisələrin payı. Yalan xəbərdarlıq payı = real hadisəsi olmayan xəbərdarlıqların payı. "
                 "Persistence = bu günkü PM2.5 həddən yuxarıdırsa xəbərdarlıq."))
    st.subheader(T("10 biggest missed events", "Qaçırılan ən böyük 10 hadisə"))
    miss = d[(~al_m) & ev].nlargest(10, "y")[["station", "date", "PM2.5", "forecast", "upper", "y"]].copy()
    miss["date"] = miss["date"].dt.date
    miss.columns = [T("Station", "Stansiya"), T("Date", "Tarix"), T("PM2.5 today", "PM2.5 bu gün"), T("Forecast", "Proqnoz"),
                    T("Upper 80%", "Yuxarı 80%"), T("Actual (next day)", "Faktiki (sabah)")]
    st.dataframe(miss.round(1), hide_index=True)

# ---------------- ERROR ANALYSIS ----------------
elif page == ERR:
    st.title(T("Error analysis and example cases (test period)", "Xəta analizi və nümunələr (test dövrü)"))
    e = data.copy()
    e["month"] = e["date"].dt.to_period("M").astype(str)
    cols = ["station", "date", "PM2.5", "y", "forecast", "model_err"]
    shown = {"station": "Station", "date": "Date", "PM2.5": "PM2.5 today", "y": "Actual (next day)", "forecast": "Forecast", "model_err": "Abs. error"}

    def tbl(df):
        return df[cols].assign(date=df["date"].dt.date).round(1).rename(columns=shown)

    ren = {"model_err": "Model", "persist_err": "Persistence"}
    st.subheader("Mean absolute error (MAE) by month")
    st.bar_chart(e.groupby("month")[["model_err", "persist_err"]].mean().rename(columns=ren), color=["#0d9488", "#f97316"], stack=False)
    st.subheader("MAE by station")
    by_s = e.groupby("station")[["model_err", "persist_err"]].mean().rename(columns=ren)
    st.dataframe(by_s.style.background_gradient(cmap="YlOrRd", axis=None).format("{:.1f}"))

    st.subheader("Category agreement")
    st.caption("How often does the forecast PM2.5 category match the actual one?")
    e["real_cat"], e["fc_cat"] = e["y"].apply(cat_name), e["forecast"].apply(cat_name)
    gap = (e["real_cat"].map(NAMES.index) - e["fc_cat"].map(NAMES.index)).abs()
    k1, k2 = st.columns(2)
    k1.metric("Same category", pct((gap == 0).mean()))
    k2.metric("Within 1 category", pct((gap <= 1).mean()))
    ct = pd.crosstab(e["real_cat"], e["fc_cat"]).reindex(index=NAMES, columns=NAMES, fill_value=0)
    st.dataframe(ct.rename_axis(index="Actual", columns="Forecast").style.background_gradient(cmap="Blues"))

    st.subheader("Example cases")
    med = e["model_err"].median()
    st.markdown("**Best 3 forecasts**")
    st.dataframe(tbl(e.nsmallest(3, "model_err")))
    st.markdown(f"**Typical 3 forecasts** (median error {med:.1f} µg/m³)")
    st.dataframe(tbl(e.loc[(e["model_err"] - med).abs().nsmallest(3).index]))
    st.markdown("**10 largest errors**")
    st.dataframe(tbl(e.nlargest(10, "model_err")))

    st.subheader(T("Correct and incorrect category forecasts", "Düzgün və yanlış kateqoriya proqnozları"))
    sgap = e["real_cat"].map(NAMES.index) - e["fc_cat"].map(NAMES.index)
    case_cols = ["station", "date", "y", "forecast", "real_cat", "fc_cat"]
    case_names = {"station": T("Station", "Stansiya"), "date": T("Date", "Tarix"), "y": T("Actual (next day)", "Faktiki (sabah)"), "forecast": T("Forecast", "Proqnoz"),
                  "real_cat": T("Actual category", "Faktiki kateqoriya"), "fc_cat": T("Forecast category", "Proqnoz kateqoriyası")}

    def case_tbl(df_):
        return df_[case_cols].assign(date=df_["date"].dt.date).round(0).rename(columns=case_names)

    right_ = e[(sgap == 0) & (e["y"] > 55.4)]
    wrong_ = e[sgap.abs() >= 2]
    st.markdown(T("**Correct on polluted days** (same category, actual PM2.5 above 55 µg/m³)", "**Çirkli günlərdə düzgün** (eyni kateqoriya, faktiki PM2.5 55 µg/m³-dən yuxarı)"))
    st.dataframe(case_tbl(right_.nlargest(3, "y")), hide_index=True)
    st.markdown(T("**Wrong by 2 or more categories**", "**2 və daha çox kateqoriya səhv**"))
    if wrong_.empty:
        st.success(T("No forecast is off by 2 or more categories.", "Heç bir proqnoz 2 və daha çox kateqoriya səhv deyil."))
    else:
        st.dataframe(case_tbl(wrong_.nlargest(5, "y")), hide_index=True)
        st.markdown(T(f"{len(wrong_)} station-days are off by 2 or more categories. {(wrong_['forecast'] < wrong_['y']).mean():.0%} of them are under-forecasts, "
                      f"and {(wrong_['y'] > 125.4).mean():.0%} happen on days with actual PM2.5 above 125 µg/m³. The model's main weakness is sharp peaks.",
                      f"{len(wrong_)} stansiya-günü 2 və daha çox kateqoriya səhvdir. Bunların {(wrong_['forecast'] < wrong_['y']).mean():.0%}-i az proqnozdur, "
                      f"{(wrong_['y'] > 125.4).mean():.0%}-i isə faktiki PM2.5-in 125 µg/m³-dən yuxarı olduğu günlərdə baş verir. Modelin əsas zəifliyi kəskin piklərdir."))

    st.download_button("Download forecasts as CSV", e.drop(columns=["month", "real_cat", "fc_cat"]).to_csv(index=False), "forecasts.csv")

# ---------------- WORLD AIR QUALITY (IQAir-style page) ----------------
elif page == WORLD:
    q = st.text_input("Search", placeholder="Search any country, city or location…", label_visibility="collapsed")
    found = None
    if q.strip():
        res = []
        try:
            res = geocode(q.strip())
            if not res:
                st.info("No place found. Try another spelling.")
        except Exception as ex:
            st.warning(f"Search is not available right now ({type(ex).__name__}). Check your internet connection.")
        if res:
            labels = [", ".join(x for x in (r.get("name"), r.get("admin1"), r.get("country")) if x) for r in res]
            choice = st.selectbox("Search results", labels) if len(res) > 1 else labels[0]
            r = res[labels.index(choice)]
            try:
                fa, fw = fetch_place(r["latitude"], r["longitude"])
                found = make_point(r["name"], r.get("country", ""), "", r["latitude"], r["longitude"], fa, fw)
                if found is None:
                    st.warning("The service has no air-quality value for this place right now.")
            except Exception as ex:
                st.warning(f"Could not load data for this place ({type(ex).__name__}).")
    if found:
        c1, c2 = st.columns([1, 1.6])
        with c1:
            place_panel(found)
        with c2:
            show_fig(make_map([found], found["name"], (found["lat"], found["lon"]), 6, 34, height=430))
        forecast_section(fa, found["name"])
        st.divider()

    st.title("Air quality in the world")
    st.caption(f"US AQI and PM2.5 air pollution in the world • {datetime.now(timezone.utc):%H:%M, %d %b} UTC")
    with st.spinner("Loading live data for the world's major cities..."):
        try:
            pts, failed = fetch_world()
        except Exception as ex:
            st.error(f"Could not load live data: {ex}")
            st.stop()
    st.markdown(f'<div class="wxbox"><b>Data attribution</b><br>{len(pts)} major cities · Copernicus CAMS model via Open-Meteo · '
                f'modelled estimates, not station measurements{f" · {failed} cities returned no data" if failed else ""}</div>', unsafe_allow_html=True)

    region = st.selectbox("Region", list(REGION_VIEW))
    shown = pts if region == "World" else [p for p in pts if p["region"] == region]
    if not shown:
        st.info("No data for this region right now.")
    else:
        la, lo, z = REGION_VIEW[region]
        show_fig(make_map(shown, "", (la, lo), 0.85 if region == "World" else z, 15 if region == "World" else 28, height=560, labels=(region != "World")))
        st.markdown(legend_strip(), unsafe_allow_html=True)
        st.caption("Colours follow the US AQI categories (0-50, 51-100, 101-150, 151-200, 201-300, 301+). Hover a circle for details.")

    ranked = sorted(pts, key=lambda p: -p["value"])
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Live AQI global major city ranking")
        rows = "".join(f'<div class="rr"><span>{i}</span><span>{p["name"]}<small>{p["country"]}</small></span>{pill(p["value"], p["idx"])}</div>'
                       for i, p in enumerate(ranked[:10], 1))
        st.markdown(f'<div class="rank"><div class="rh"><span>#</span><span>Major city</span><span>US AQI</span></div>{rows}</div>', unsafe_allow_html=True)
    with right:
        st.subheader("World most polluted city")
        st.markdown(hl_card(ranked[0]), unsafe_allow_html=True)
        st.subheader("World cleanest city")
        st.markdown(hl_card(ranked[-1]), unsafe_allow_html=True)
        st.caption(f"Among the {len(pts)} major cities in this dashboard, right now.")

    st.subheader("Country ranking")
    agg = {}
    for p in pts:
        agg.setdefault(p["country"], []).append(p["value"])
    crows = sorted(((c, sum(v) / len(v), len(v)) for c, v in agg.items()), key=lambda x: -x[1])

    def country_table(items):
        body = "".join(f'<div class="rr"><span>{i}</span><span>{c}<small>{n} {"city" if n == 1 else "cities"}</small></span>{pill(v, aqi_idx(v))}</div>'
                       for i, (c, v, n) in enumerate(items, 1))
        return f'<div class="rank"><div class="rh"><span>#</span><span>Country</span><span>Avg AQI</span></div>{body}</div>'

    w1, w2 = st.columns(2)
    w1.markdown("**Highest average AQI right now**")
    w1.markdown(country_table(crows[:10]), unsafe_allow_html=True)
    w2.markdown("**Lowest average AQI right now**")
    w2.markdown(country_table(crows[::-1][:10]), unsafe_allow_html=True)
    st.caption("Average of the major cities listed here, at this moment. This is not an annual national ranking based on station data.")

    st.subheader("Browse by country")
    cs = sorted(agg)
    country = st.selectbox("Country", cs, index=cs.index("Azerbaijan") if "Azerbaijan" in cs else 0, key="browse_country")
    cp = sorted((p for p in pts if p["country"] == country), key=lambda p: -p["value"])
    body = "".join(f'<div class="rr"><span>{i}</span><span>{p["name"]}<small>{p["main"]}</small></span>{pill(p["value"], p["idx"])}</div>' for i, p in enumerate(cp, 1))
    st.markdown(f'<div class="rank"><div class="rh"><span>#</span><span>City</span><span>US AQI</span></div>{body}</div>', unsafe_allow_html=True)

    info_section()
    sources_section()

# ---------------- CITY TREND & COMPARISON ----------------
elif page == CITYCMP:
    st.title(T("City trend and comparison", "Şəhər trendi və müqayisəsi"))
    tab_t, tab_k = st.tabs([T("Last 7 days + next 5 days", "Son 7 gün + növbəti 5 gün"), T("Compare 2-5 cities", "2-5 şəhəri müqayisə et")])
    with tab_t:
        names = [c[0] for c in CITIES]
        city = st.selectbox(T("City", "Şəhər"), names, index=names.index("Baku") if "Baku" in names else 0, key="trend_city")
        c = next(x for x in CITIES if x[0] == city)
        try:
            js = fetch_trend(c[3], c[4])
            h = hourly_df(js)
            now = pd.Timestamp(js["current"]["time"])
        except Exception as ex:
            st.error(T(f"Could not load data ({type(ex).__name__}).", f"Data yüklənmədi ({type(ex).__name__})."))
            st.stop()
        past, fut = h[h["time"] <= now], h[h["time"] > now]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(T("Past 7 days: mean", "Son 7 gün: orta"), f"{past['pm25'].mean():.0f} µg/m³")
        m2.metric(T("Past 7 days: max", "Son 7 gün: maks"), f"{past['pm25'].max():.0f} µg/m³")
        m3.metric(T("Next 5 days: mean", "Növbəti 5 gün: orta"), f"{fut['pm25'].mean():.0f} µg/m³" if len(fut) else "n/a")
        m4.metric(T("Next 5 days: max", "Növbəti 5 gün: maks"), f"{fut['pm25'].max():.0f} µg/m³" if len(fut) else "n/a")
        top = max(60.0, float(h["pm25"].max()) * 1.15)
        fig = go.Figure()
        add_bands(fig, top)
        fig.add_trace(go.Scatter(x=past["time"], y=past["pm25"], mode="lines", name=T("Past (model analysis)", "Keçmiş (model analizi)"), line=dict(color="#475569", width=2.4)))
        fig.add_trace(go.Scatter(x=fut["time"], y=fut["pm25"], mode="lines", name=T("Forecast", "Proqnoz"), line=dict(color="#1d4ed8", width=2.4)))
        fig.add_shape(type="line", x0=now.to_pydatetime(), x1=now.to_pydatetime(), y0=0, y1=1, yref="paper", line=dict(color="#222", dash="dash", width=1.5))
        fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="PM2.5 (µg/m³)", yaxis_range=[0, top], legend=dict(orientation="h"))
        show_fig(fig)
        st.caption(T("The dashed line is 'now' (local time of the city). Source: Open-Meteo / CAMS model, not station measurements.",
                     "Qırıq xətt 'indi' deməkdir (şəhərin yerli vaxtı). Mənbə: Open-Meteo / CAMS modeli, stansiya ölçməsi deyil."))
    with tab_k:
        st.caption(T("Pick 2 to 5 cities. Hourly PM2.5 forecasts for the next 5 days are shown side by side (each city in its local time).",
                     "2-5 şəhər seç. Növbəti 5 gün üçün saatlıq PM2.5 proqnozları yan-yana göstərilir (hər şəhər öz yerli vaxtı ilə)."))
        names = [c[0] for c in CITIES]
        chosen = st.multiselect(T("Cities", "Şəhərlər"), names, default=[n for n in ("Baku", "Istanbul", "Delhi") if n in names], max_selections=5)
        if len(chosen) < 2:
            st.info(T("Select at least 2 cities.", "Ən azı 2 şəhər seç."))
            st.stop()
        fig, rows, top = go.Figure(), [], 60.0
        for nm in chosen:
            c = next(x for x in CITIES if x[0] == nm)
            try:
                a, _ = fetch_place(c[3], c[4])
                h = hourly_df(a)
            except Exception as ex:
                st.warning(T(f"No data for {nm} ({type(ex).__name__}).", f"{nm} üçün data yoxdur ({type(ex).__name__})."))
                continue
            top = max(top, float(h["pm25"].max()) * 1.15)
            fig.add_trace(go.Scatter(x=h["time"], y=h["pm25"], mode="lines", name=nm, line=dict(width=2.4)))
            rows.append({T("City", "Şəhər"): nm, T("Country", "Ölkə"): c[1], T("Current US AQI", "Cari US AQI"): (a.get("current") or {}).get("us_aqi"),
                         T("5-day max PM2.5", "5 günlük maks PM2.5"): round(h["pm25"].max(), 1), T("5-day mean PM2.5", "5 günlük orta PM2.5"): round(h["pm25"].mean(), 1),
                         T("Worst category", "Ən pis kateqoriya"): cat_name(h["pm25"].max())})
        if rows:
            add_bands(fig, top)
            fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="PM2.5 (µg/m³)", yaxis_range=[0, top], legend=dict(orientation="h"))
            show_fig(fig)
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(T("Open-Meteo / CAMS model forecast. Coloured bands are US EPA PM2.5 categories.", "Open-Meteo / CAMS model proqnozu. Rəngli zolaqlar US EPA PM2.5 kateqoriyalarıdır."))

# ---------------- CROSS-CITY ANALYSIS ----------------
elif page == XCITY:
    st.title(T("Cross-city analysis", "Şəhərlərarası təhlil"))
    st.caption(T("Is AQI related to wind, temperature, humidity or pressure across the world's major cities right now?",
                 "Hazırda dünyanın böyük şəhərlərində AQI külək, temperatur, rütubət və təzyiqlə əlaqəlidirmi?"))
    try:
        pts, failed = fetch_world()
    except Exception as ex:
        st.error(T(f"Could not load live data: {ex}", f"Canlı data yüklənmədi: {ex}"))
        st.stop()
    df = pd.DataFrame([{"city": p["name"], "region": p["region"], "AQI": p["value"], "ws": p["ws"], "temp": p["temp"], "hum": p["hum"], "pres": p["pres"]} for p in pts])
    for c in ("AQI", "ws", "temp", "hum", "pres"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    labels = {"ws": T("Wind speed (m/s)", "Küləyin sürəti (m/s)"), "temp": T("Temperature (°C)", "Temperatur (°C)"),
              "hum": T("Humidity (%)", "Rütubət (%)"), "pres": T("Pressure (hPa)", "Təzyiq (hPa)")}
    xv = st.selectbox(T("Compare AQI with", "AQI-ni bununla müqayisə et"), list(labels), format_func=labels.get)
    d = df[["city", "region", "AQI", xv]].dropna()
    if len(d) < 5:
        st.warning(T(f"Weather data is missing for most cities ({len(d)} of {len(df)} have it). Wait a minute and press the button.",
                     f"Şəhərlərin çoxu üçün hava datası yoxdur ({len(df)} şəhərdən {len(d)}-də var). Bir dəqiqə gözləyib düyməyə bas."))
        if st.session_state.get("wx_error"):
            st.code(st.session_state["wx_error"])
        if st.button(T("🔄 Reload data", "🔄 Datanı yenilə")):
            st.cache_data.clear()
            for k in [k for k in st.session_state if str(k).startswith("wx_bad_")]:
                del st.session_state[k]
            st.rerun()
        st.stop()
    fig = go.Figure()
    for r in sorted(d["region"].unique()):
        sub = d[d["region"] == r]
        fig.add_trace(go.Scatter(x=sub[xv], y=sub["AQI"], mode="markers", name=r, text=sub["city"], marker=dict(size=9, opacity=0.85),
                                 hovertemplate="%{text}<br>x=%{x}<br>AQI=%{y}<extra></extra>"))
    slope, icpt = np.polyfit(d[xv], d["AQI"], 1)
    xs = np.linspace(d[xv].min(), d[xv].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + icpt, mode="lines", name=T("Trend line", "Trend xətti"), line=dict(color="#111", dash="dash")))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=labels[xv], yaxis_title="US AQI")
    show_fig(fig)
    k1, k2, k3 = st.columns(3)
    k1.metric(T("Cities used", "İstifadə olunan şəhər"), len(d))
    k2.metric("Pearson r", f"{d[xv].corr(d['AQI']):.2f}")
    k3.metric("Spearman ρ", f"{d[xv].corr(d['AQI'], method='spearman'):.2f}")
    sp = df[["AQI", "ws", "temp", "hum", "pres"]].corr(method="spearman")["AQI"].drop("AQI").rename(index=labels)
    st.subheader(T("Spearman correlation of AQI with each variable", "AQI-nin hər dəyişənlə Spearman korrelyasiyası"))
    st.bar_chart(sp)
    st.caption(T("This is a snapshot of one moment. Correlation is not cause and effect, and cities differ in sources, geography and season.",
                 "Bu, bir anın görüntüsüdür. Korrelyasiya səbəb-nəticə demək deyil; şəhərlər mənbələrinə, coğrafiyasına və fəslinə görə fərqlənir."))

# ================= BOTH SECTIONS: REPORT =================
elif page == REPORT:
    st.title(T("Report", "Hesabat"))
    try:
        title, lines, tbl, fig = build_report(sec)
    except Exception as ex:
        st.error(T(f"Could not build the report: {ex}", f"Hesabat hazırlana bilmədi: {ex}"))
        st.stop()
    st.subheader(title)
    for ln in lines:
        st.markdown(f"- {ln}")
    st.dataframe(tbl, hide_index=True)
    pdf_bytes = make_pdf(title, lines, tbl, fig)
    docx_bytes = make_docx(title, lines, tbl, fig) if HAS_DOCX else None
    st.pyplot(fig)
    plt.close(fig)
    d1, d2 = st.columns(2)
    d1.download_button(T("⬇️ Download PDF", "⬇️ PDF yüklə"), pdf_bytes, "report.pdf", "application/pdf")
    if docx_bytes:
        d2.download_button(T("⬇️ Download Word", "⬇️ Word yüklə"), docx_bytes, "report.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    else:
        d2.info(T("For Word export run: pip install python-docx", "Word ixracı üçün işlət: pip install python-docx"))

# ---------------- LIMITATIONS & SOURCES ----------------
elif page == LIM:
    st.title("Limitations and sources")
    st.subheader("Limitations")
    st.markdown(f"""
- **The data is old** (March 2013 – February 2017) and covers **one city** (Beijing). The results cannot be generalised to other cities or to today.
- **The interval is wide** (average ~{MT['interval']['width']:.0f} µg/m³): the forecast is a probability range, not an exact number.
- **The model misses sharp peaks.** For example, on 2016-12-31 the actual next-day PM2.5 was 306-499 µg/m³ across stations, while the forecast was about 113-223.
- **The target is PM2.5 concentration, not the official AQI.** Categories follow US EPA breakpoints and the label can flip for values near a boundary.
- **The anomaly evaluation is partly circular:** the reference is "the top 5% PM2.5 days" and the model sees PM2.5 as a feature.
- **The unseen-station test** is only within the same city.
- Short gaps in the data were filled from the past only (forward fill, limit 3 hours).
- The world map and the world page show Open-Meteo / CAMS model estimates at city coordinates, not station measurements and not this project's model.
- Beijing station positions on the map are approximate and are not part of the dataset.
- This is an educational demo and is not meant for professional decisions.
""")
    st.subheader("Source")
    st.markdown("Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. "
                "https://doi.org/10.24432/C5RK5G")
    st.markdown("US EPA. *Technical Assistance Document for the Reporting of Daily Air Quality: the Air Quality Index (AQI)* (2024 revision): PM2.5 category breakpoints.")
    st.markdown("Live map data and place search: Open-Meteo.com (https://open-meteo.com), air quality data based on CAMS (Copernicus Atmosphere Monitoring Service), CC BY 4.0.")
    st.subheader(T("Ethics and licence", "Etika və lisenziya"))
    st.markdown(T("The data contains no personal information. The dataset is licensed under CC BY 4.0, which allows sharing and adaptation with credit to the source (see above).",
                  "Datada şəxsi məlumat yoxdur. Dataset CC BY 4.0 lisenziyası altındadır, mənbəyə istinadla paylaşmağa və uyğunlaşdırmağa icazə verir (yuxarıya bax)."))
    st.subheader(T("Tools and AI assistance", "Alətlər və AI köməyi"))
    st.markdown(T("Python, pandas, scikit-learn, matplotlib, plotly, Streamlit. The project plan, the dashboard code and parts of the analysis code were prepared with the help of Claude (Anthropic AI). "
                  "All numbers in this dashboard come from code run on the project's data and from the Open-Meteo API.",
                  "Python, pandas, scikit-learn, matplotlib, plotly, Streamlit. Layihə planı, dashboard kodu və analiz kodunun bir hissəsi Claude (Anthropic AI) köməyi ilə hazırlanıb. "
                  "Dashboard-dakı bütün rəqəmlər layihənin datası üzərində işləyən koddan və Open-Meteo API-dən gəlir."))
    st.subheader(T("Reproducibility", "Təkrar istehsal"))
    st.markdown(T("Files next to `app.py`: `model.joblib`, `test_data.csv`, `metrics.json`, optional `demo_video.mp4`. Install the libraries from `requirements.txt` "
                  "(use the same scikit-learn version as in the notebook) and run `streamlit run app.py`.",
                  "`app.py` ilə yanaşı fayllar: `model.joblib`, `test_data.csv`, `metrics.json`, istəyə görə `demo_video.mp4`. Kitabxanaları `requirements.txt`-dən qur "
                  "(notebook-dakı scikit-learn versiyasını işlət) və `streamlit run app.py` yaz."))

# ---------------- FOOTER ----------------
st.markdown('<div class="footer">' + T(
    "AirWatch · Beijing PM2.5 forecast project · Data: UCI Beijing Multi-Site Air Quality and Open-Meteo / Copernicus CAMS (both CC BY 4.0) · Educational demo, not for professional decisions.",
    "AirWatch · Pekin PM2.5 proqnoz layihəsi · Data: UCI Beijing Multi-Site Air Quality və Open-Meteo / Copernicus CAMS (hər ikisi CC BY 4.0) · Təhsil demosudur, peşəkar qərarlar üçün deyil.") + "</div>",
    unsafe_allow_html=True)
