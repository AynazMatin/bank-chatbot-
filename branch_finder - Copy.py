"""Branch finder using Haversine distance and OpenStreetMap geocoding."""

import re
from math import asin, cos, radians, sin, sqrt
from typing import Any

import pandas as pd

try:
    from geopy.geocoders import Nominatim

    GEOPY_AVAILABLE = True
except ImportError:
    GEOPY_AVAILABLE = False

try:
    import folium

    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False

COORD_PATTERN = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*[,،]\s*(-?\d+(?:\.\d+)?)\s*$"
)


def parse_coordinates(text: str) -> tuple[float, float] | None:
    """Parse latitude and longitude from text like '35.7219, 51.3347'."""
    if not text:
        return None
    match = COORD_PATTERN.match(text.strip())
    if not match:
        return None
    lat, lng = float(match.group(1)), float(match.group(2))
    if -90 <= lat <= 90 and -180 <= lng <= 180:
        return lat, lng
    return None


def geocode_address(address: str) -> tuple[float, float] | None:
    """Convert a Tehran address to coordinates using Nominatim."""
    if not GEOPY_AVAILABLE or not address:
        return None

    try:
        geolocator = Nominatim(user_agent="bank_saman_chatbot_v1")
        query = f"{address}, Tehran, Iran"
        location = geolocator.geocode(query, country_codes="ir", timeout=10)
        if location:
            return location.latitude, location.longitude
    except Exception:
        return None
    return None


def resolve_location(text: str) -> tuple[float, float] | None:
    """Resolve user location from coordinates or address."""
    coords = parse_coordinates(text)
    if coords:
        return coords
    return geocode_address(text)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in kilometers between two points."""
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    return r * c


def load_branches(data_path: str) -> pd.DataFrame:
    """Load branch dataset."""
    df = pd.read_csv(data_path)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lng"] = pd.to_numeric(df["lng"], errors="coerce")
    return df.dropna(subset=["lat", "lng"])


def find_nearest_branch(
    user_lat: float,
    user_lng: float,
    branches_df: pd.DataFrame,
) -> tuple[pd.Series, float]:
    """Find the nearest branch to user coordinates."""
    distances = branches_df.apply(
        lambda row: haversine(user_lat, user_lng, row["lat"], row["lng"]),
        axis=1,
    )
    idx = distances.idxmin()
    return branches_df.loc[idx], float(distances.loc[idx])


def format_branch_response(branch: pd.Series, distance_km: float) -> str:
    """Format branch information for chatbot response."""
    phone = branch.get("phone", "")
    phone_text = f"\n- تلفن: {phone}" if pd.notna(phone) and str(phone).strip() else ""
    services = branch.get("services", "")
    services_text = (
        f"\n- خدمات: {str(services).replace('|', '، ')}"
        if pd.notna(services) and str(services).strip()
        else ""
    )
    osm_link = (
        f"https://www.openstreetmap.org/?mlat={branch['lat']}&mlon={branch['lng']}"
        f"#map=16/{branch['lat']}/{branch['lng']}"
    )

    return (
        f"نزدیک‌ترین شعبه بانک سامان به شما:\n"
        f"- نام شعبه: {branch['branch_name']}\n"
        f"- کد شعبه: {branch['branch_code']}\n"
        f"- آدرس: {branch['address']}\n"
        f"- فاصله تقریبی: {distance_km:.2f} کیلومتر"
        f"{phone_text}"
        f"{services_text}\n"
        f"- مسیریابی OpenStreetMap: {osm_link}"
    )


def create_branch_map(
    user_coords: tuple[float, float],
    branch_coords: tuple[float, float],
    branch_name: str = "شعبه بانک سامان",
) -> Any | None:
    """Create a folium map with user and branch markers."""
    if not FOLIUM_AVAILABLE:
        return None

    user_lat, user_lng = user_coords
    branch_lat, branch_lng = branch_coords
    center_lat = (user_lat + branch_lat) / 2
    center_lng = (user_lng + branch_lng) / 2

    fmap = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=13,
        tiles="OpenStreetMap",
    )
    folium.Marker(
        [user_lat, user_lng],
        popup="موقعیت شما",
        tooltip="موقعیت شما",
        icon=folium.Icon(color="blue", icon="user"),
    ).add_to(fmap)
    folium.Marker(
        [branch_lat, branch_lng],
        popup=branch_name,
        tooltip=branch_name,
        icon=folium.Icon(color="red", icon="info-sign"),
    ).add_to(fmap)
    folium.PolyLine(
        locations=[[user_lat, user_lng], [branch_lat, branch_lng]],
        color="green",
        weight=2,
        opacity=0.7,
    ).add_to(fmap)
    return fmap


def geocoding_available() -> bool:
    """Check if geopy geocoding is available."""
    return GEOPY_AVAILABLE


def folium_available() -> bool:
    """Check if folium is available."""
    return FOLIUM_AVAILABLE
