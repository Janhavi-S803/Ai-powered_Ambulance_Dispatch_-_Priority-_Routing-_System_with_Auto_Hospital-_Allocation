"""Real-time Ambulance Dispatch Engine."""
from __future__ import annotations

import asyncio
import math
from typing import TypedDict

import aiohttp


class AmbulanceDict(TypedDict):
    """Ambulance data structure."""
    id: str
    lat: float
    lon: float
    type: str
    available: bool
    fuel: float
    current_task: int
    status: str


class EmergencyCallDict(TypedDict):
    """Emergency call data structure."""
    id: str
    lat: float
    lon: float
    type: str
    priority: int
    timestamp: float


class AmbulanceResultDict(TypedDict):
    """Result structure for ambulance dispatch."""
    best_ambulance_id: str
    score: float
    alternatives: list[dict[str, str | float]]
    base_distance_km: float
    time_estimated_min: float


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points in kilometers.
    
    Uses the Haversine formula to compute distance between two lat/lon coordinates.
    """
    R = 6371.0

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)

    a = (math.sin(delta_lat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


async def get_traffic_delay(
    lat1: float, lon1: float, lat2: float, lon2: float, *, mode: str = "driving"
) -> float:
    """
    Fetch traffic delay between two points using OSRM API.
    
    Args:
        lat1: Origin latitude
        lon1: Origin longitude
        lat2: Destination latitude
        lon2: Destination longitude
        mode: Travel mode (default: driving)
    
    Returns:
        Traffic delay in minutes
    """
    osrm_url = (
        f"http://router.project-osrm.org/route/v1/{mode}/"
        f"{lon1},{lat1};{lon2},{lat2}?overview=false"
    )

    async with aiohttp.ClientSession() as session:
        async with session.get(osrm_url, timeout=aiohttp.ClientTimeout(total=5)) as response:
            if response.status == 200:
                data = await response.json()
                duration_seconds = data["routes"][0]["duration"]
                distance_meters = data["routes"][0]["distance"]
                
                base_time_min = duration_seconds / 60
                traffic_delay_min = base_time_min * 0.15
                
                return traffic_delay_min
            
            return 5.0


async def get_traffic_delay_mock(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Mock traffic delay function for testing/development.
    
    Returns a simulated traffic delay based on distance.
    """
    distance = haversine_distance(lat1, lon1, lat2, lon2)
    base_delay = distance * 0.5
    jitter = asyncio.to_thread(lambda: (hash((lat1, lon1, lat2, lon2)) % 100) / 100)
    return base_delay + 2.0


def compute_utility_score(
    base_distance: float,
    traffic_delay: float,
    ambulance_type: str,
    call_type: str,
    current_task_count: int,
) -> float:
    """
    Compute the utility score for an ambulance dispatch decision.
    
    Score = 1/(base_distance + traffic_delay) * suitability_bonus * load_penalty
    
    Args:
        base_distance: Distance in kilometers
        traffic_delay: Traffic delay in minutes
        ambulance_type: Type of ambulance (ALS/BLS/neonatal)
        call_type: Type required for the emergency call
        current_task_count: Number of current tasks assigned
    
    Returns:
        Utility score (higher is better)
    """
    suitability_bonus = 1.0 if ambulance_type == call_type else 0.5
    
    load_penalty = 1.0 / (1 + current_task_count)
    
    effective_distance = base_distance + traffic_delay / 60 * 15
    
    if effective_distance <= 0:
        return float("inf")
    
    return (1.0 / effective_distance) * suitability_bonus * load_penalty


async def choose_ambulance(
    call: EmergencyCallDict, ambulances: list[AmbulanceDict]
) -> AmbulanceResultDict:
    """
    Choose the best ambulance for an emergency call.
    
    Filters available ambulances, computes utility scores, and returns
    the best option along with top-3 alternatives.
    
    Args:
        call: Emergency call details
        ambulances: List of all ambulances
    
    Returns:
        Dispatch decision with best ambulance and alternatives
    """
    available_ambulances = [amb for amb in ambulances if amb["available"]]
    
    if not available_ambulances:
        raise ValueError("No available ambulances")
    
    scored_ambulances: list[tuple[AmbulanceDict, float, float]] = []
    
    tasks = []
    for amb in available_ambulances:
        base_distance = haversine_distance(call["lat"], call["lon"], amb["lat"], amb["lon"])
        task = get_traffic_delay(amb["lat"], amb["lon"], call["lat"], call["lon"])
        tasks.append((amb, base_distance, task))
    
    results = await asyncio.gather(*[t[2] for t in tasks], return_exceptions=True)
    
    for i, (amb, base_distance, _) in enumerate(tasks):
        traffic_delay = results[i] if not isinstance(results[i], Exception) else 5.0
        
        score = compute_utility_score(
            base_distance=base_distance,
            traffic_delay=traffic_delay,
            ambulance_type=amb["type"],
            call_type=call["type"],
            current_task_count=amb["current_task"],
        )
        
        scored_ambulances.append((amb, score, base_distance))
    
    scored_ambulances.sort(key=lambda x: x[1], reverse=True)
    
    best = scored_ambulances[0]
    best_ambulance_id = best[0]["id"]
    best_score = best[1]
    best_distance = best[2]
    
    avg_speed_kmh = 40.0
    base_time = best_distance / avg_speed_hr_to_min(best_distance)
    traffic_delay_best = 0.0
    for i, (amb, _, dist) in enumerate(scored_ambulances):
        if amb["id"] == best_ambulance_id:
            traffic_delay_best = results[i] if not isinstance(results[i], Exception) else 5.0
            break
    time_estimated = base_time + traffic_delay_best
    
    alternatives = [
        {
            "id": amb["id"],
            "score": score,
        }
        for amb, score, _ in scored_ambulances[1:4]
    ]
    
    return AmbulanceResultDict(
        best_ambulance_id=best_ambulance_id,
        score=round(best_score, 4),
        alternatives=alternatives,
        base_distance_km=round(best_distance, 2),
        time_estimated_min=round(time_estimated, 1),
    )


def avg_speed_hr_to_min(distance_km: float, avg_speed_kmh: float = 40.0) -> float:
    """Convert average speed to minutes per kilometer."""
    return (distance_km / avg_speed_kmh) * 60


async def main():
    """Demo function to test the dispatch engine."""
    ambulances: list[AmbulanceDict] = [
        {"id": "AMB-001", "lat": 40.7128, "lon": -74.0060, "type": "ALS", "available": True, "fuel": 0.8, "current_task": 0, "status": "active"},
        {"id": "AMB-002", "lat": 40.7580, "lon": -73.9855, "type": "BLS", "available": True, "fuel": 0.9, "current_task": 1, "status": "active"},
        {"id": "AMB-003", "lat": 40.6892, "lon": -74.0445, "type": "neonatal", "available": True, "fuel": 0.7, "current_task": 0, "status": "active"},
        {"id": "AMB-004", "lat": 40.7484, "lon": -73.9857, "type": "ALS", "available": False, "fuel": 0.5, "current_task": 2, "status": "maintenance"},
        {"id": "AMB-005", "lat": 40.7061, "lon": -74.0087, "type": "BLS", "available": True, "fuel": 0.6, "current_task": 0, "status": "active"},
    ]
    
    emergency_call: EmergencyCallDict = {
        "id": "CALL-001",
        "lat": 40.7300,
        "lon": -73.9950,
        "type": "ALS",
        "priority": 1,
        "timestamp": 1234567890.0,
    }
    
    result = await choose_ambulance(emergency_call, ambulances)
    
    print("Dispatch Result:")
    print(f"  Best Ambulance: {result['best_ambulance_id']}")
    print(f"  Score: {result['score']}")
    print(f"  Distance: {result['base_distance_km']} km")
    print(f"  Estimated Time: {result['time_estimated_min']} min")
    print(f"  Alternatives: {result['alternatives']}")


if __name__ == "__main__":
    asyncio.run(main())
