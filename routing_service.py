"""Emergency Ambulance Routing Service using OpenStreetMap."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import TypedDict

import networkx as nx
import osmnx as ox
from osmnx import routing


ox.settings.use_cache = True
ox.settings.log_console = False


class WaypointDict(TypedDict):
    """Waypoint data structure."""
    lat: float
    lon: float


class ManeuverDict(TypedDict):
    """Maneuver data structure."""
    instruction: str
    lat: float
    lon: float
    angle: float


class RouteResultDict(TypedDict):
    """Route result structure."""
    route_waypoints: list[WaypointDict]
    estimated_time_seconds: float
    turns: list[ManeuverDict]
    distance_meters: float
    has_green_corridor: bool


@dataclass
class RouteContext:
    """Context for route tracking."""
    route: list[int]
    waypoints: list[tuple[float, float]]
    start_time: float
    last_update: float
    original_traffic: dict[int, float]


@dataclass
class RouteResult:
    """Route result with full details."""
    route_waypoints: list[WaypointDict]
    estimated_time_seconds: float
    turns: list[ManeuverDict]
    distance_meters: float
    has_green_corridor: bool


def haversine_distance_points(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Calculate distance between two points in meters."""
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    
    return 6371000 * c


def calculate_bearing(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Calculate bearing between two points in degrees."""
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360) % 360


def get_maneuver_instruction(
    current_bearing: float, next_bearing: float
) -> str:
    """Generate maneuver instruction based on turn angle."""
    angle_diff = (next_bearing - current_bearing + 360) % 360
    
    if angle_diff < 30 or angle_diff >= 330:
        return "Continue straight"
    elif 30 <= angle_diff < 60:
        return "Slight right"
    elif 60 <= angle_diff < 120:
        return "Turn right"
    elif 120 <= angle_diff < 165:
        return "Sharp right"
    elif 165 <= angle_diff < 195:
        return "U-turn"
    elif 195 <= angle_diff < 240:
        return "Sharp left"
    elif 240 <= angle_diff < 300:
        return "Turn left"
    else:
        return "Slight left"


async def get_graph_for_region(
    lat: float, lon: float, radius_m: int = 5000
) -> nx.MultiDiGraph:
    """Get road graph for a region centered on given coordinates."""
    return ox.graph_from_point((lat, lon), dist=radius_m, network_type="drive")


def apply_traffic_weights(
    G: nx.MultiDiGraph, traffic_weights: dict[int, float]
) -> nx.MultiDiGraph:
    """Apply traffic delay multipliers to graph edges."""
    for u, v, data in G.edges(data=True):
        edge_id = G.edges[u, v].get("osmid") or f"{u}-{v}"
        if isinstance(edge_id, list):
            edge_id = hash(tuple(edge_id))
        
        multiplier = traffic_weights.get(u, 1.0) * traffic_weights.get(v, 1.0)
        
        if "travel_time" in data:
            data["travel_time"] *= multiplier
        
    return G


def detect_traffic_signal_nodes(G: nx.MultiDiGraph, route: list[int]) -> int:
    """Count traffic signal nodes along the route."""
    signal_count = 0
    for node in route:
        if G.nodes[node].get("highway") == "traffic_signals":
            signal_count += 1
    return signal_count


def reconstruct_waypoints(G: nx.MultiDiGraph, route: list[int]) -> list[WaypointDict]:
    """Reconstruct waypoints from route nodes."""
    waypoints: list[WaypointDict] = []
    
    for node in route:
        lat = G.nodes[node]["y"]
        lon = G.nodes[node]["x"]
        waypoints.append({"lat": lat, "lon": lon})
    
    return waypoints


def generate_turns(
    G: nx.MultiDiGraph, route: list[int]
) -> list[ManeuverDict]:
    """Generate turn-by-turn directions from route."""
    turns: list[ManeuverDict] = []
    
    if len(route) < 3:
        return turns
    
    for i in range(1, len(route) - 1):
        prev_pos = (G.nodes[route[i - 1]]["y"], G.nodes[route[i - 1]]["x"])
        curr_pos = (G.nodes[route[i]]["y"], G.nodes[route[i]]["x"])
        next_pos = (G.nodes[route[i + 1]]["y"], G.nodes[route[i + 1]]["x"])
        
        prev_bearing = calculate_bearing(prev_pos, curr_pos)
        next_bearing = calculate_bearing(curr_pos, next_pos)
        
        instruction = get_maneuver_instruction(prev_bearing, next_bearing)
        
        turns.append({
            "instruction": instruction,
            "lat": curr_pos[0],
            "lon": curr_pos[1],
            "angle": round(next_bearing - prev_bearing, 1),
        })
    
    return turns


async def get_fastest_route(
    origin: tuple[float, float],
    destination: tuple[float, float],
    traffic_weights: dict[int, float] | None = None,
    green_corridor: bool = True,
) -> RouteResultDict:
    """
    Get fastest route between origin and destination with traffic weights.
    
    Args:
        origin: (lat, lon) tuple for start point
        destination: (lat, lon) tuple for end point
        traffic_weights: Dict mapping edge IDs to delay multiplier
        green_corridor: Enable traffic signal preemption (15-30% time reduction)
    
    Returns:
        Route with waypoints, time, turns, and green corridor status
    """
    traffic_weights = traffic_weights or {}
    
    center_lat = (origin[0] + destination[0]) / 2
    center_lon = (origin[1] + destination[1]) / 2
    distance = haversine_distance_points(origin, destination)
    radius = max(int(distance * 1.5), 3000)
    
    G = await asyncio.to_thread(get_graph_for_region, center_lat, center_lon, radius)
    
    try:
        G = await asyncio.to_thread(ox.speed.add_edge_speeds, G)
        G = await asyncio.to_thread(ox.speed.add_edge_travel_times, G)
    except AttributeError:
        G = await asyncio.to_thread(ox.add_edge_speeds, G)
        G = await asyncio.to_thread(ox.add_edge_travel_times, G)
    
    if traffic_weights:
        G = apply_traffic_weights(G, traffic_weights)
    
    orig_node = await asyncio.to_thread(ox.distance.nearest_nodes, G, origin[1], origin[0])
    dest_node = await asyncio.to_thread(ox.distance.nearest_nodes, G, destination[1], destination[0])
    
    try:
        route = await asyncio.to_thread(
            nx.shortest_path, G, orig_node, dest_node, weight="travel_time"
        )
    except nx.NetworkXNoPath:
        raise ValueError("No route found between origin and destination")
    
    waypoints = reconstruct_waypoints(G, route)
    
    total_time = 0.0
    for i in range(len(route) - 1):
        u, v = route[i], route[i + 1]
        if G.has_edge(u, v):
            edge_data = G.get_edge_data(u, v)
            if isinstance(edge_data, dict):
                for key, data in edge_data.items():
                    total_time += data.get("travel_time", 0)
    
    signal_count = detect_traffic_signal_nodes(G, route)
    has_green_corridor = green_corridor and signal_count > 0
    
    if has_green_corridor:
        reduction_factor = 0.15 + (signal_count * 0.03)
        reduction_factor = min(reduction_factor, 0.30)
        total_time *= (1 - reduction_factor)
    
    turns = generate_turns(G, route)
    
    total_distance = sum(
        G.get_edge_data(route[i], route[i + 1]).get(0, {}).get("length", 0)
        for i in range(len(route) - 1)
    )
    
    return RouteResultDict(
        route_waypoints=waypoints,
        estimated_time_seconds=round(total_time, 1),
        turns=turns,
        distance_meters=round(total_distance, 1),
        has_green_corridor=has_green_corridor,
    )


def is_off_track(
    current_pos: tuple[float, float],
    route_waypoints: list[tuple[float, float]],
    threshold_m: float = 100.0,
) -> bool:
    """Check if current position is off the planned route."""
    if not route_waypoints:
        return True
    
    min_distance = float("inf")
    for waypoint in route_waypoints:
        distance = haversine_distance_points(current_pos, waypoint)
        min_distance = min(min_distance, distance)
    
    return min_distance > threshold_m


def should_recalculate_traffic(
    current_traffic: dict[int, float],
    original_traffic: dict[int, float],
    threshold_increase: float = 1.5,
) -> bool:
    """Check if traffic has worsened significantly."""
    for node, weight in current_traffic.items():
        original = original_traffic.get(node, 1.0)
        if weight > original * threshold_increase:
            return True
    return False


async def recalculate_route_every_30s(
    old_route: RouteResult,
    current_amb_pos: tuple[float, float],
    new_traffic_data: dict[int, float],
    check_interval: float = 30.0,
) -> RouteResult | None:
    """
    Periodically check if route needs recalculation.
    
    Triggers recalculation if:
    - Vehicle is off-track by > 100m
    - Traffic has worsened significantly
    - Accident reported (traffic weight > 3.0)
    
    Args:
        old_route: Previous route result
        current_amb_pos: Current ambulance position
        new_traffic_data: Updated traffic weights
        check_interval: Seconds between checks
    
    Returns:
        New route if recalculation needed, None otherwise
    """
    waypoints_tuples = [(w["lat"], w["lon"]) for w in old_route.route_waypoints]
    
    if is_off_track(current_amb_pos, waypoints_tuples, threshold_m=100.0):
        return await get_fastest_route(
            current_amb_pos,
            waypoints_tuples[-1],
            new_traffic_data,
        )
    
    original_traffic = getattr(old_route, "original_traffic", {})
    
    if should_recalculate_traffic(new_traffic_data, original_traffic):
        return await get_fastest_route(
            current_amb_pos,
            waypoints_tuples[-1],
            new_traffic_data,
        )
    
    for node, weight in new_traffic_data.items():
        if weight > 3.0:
            return await get_fastest_route(
                current_amb_pos,
                waypoints_tuples[-1],
                new_traffic_data,
            )
    
    return None


async def run_periodic_route_monitor(
    initial_route: RouteResult,
    get_current_position: callable,
    get_traffic_updates: callable,
    duration_seconds: float = 300,
    on_recalculate: callable | None = None,
) -> list[RouteResult]:
    """
    Run periodic route monitoring.
    
    Args:
        initial_route: Starting route
        get_current_position: Async callable returning (lat, lon)
        get_traffic_updates: Async callable returning traffic dict
        duration_seconds: How long to monitor
        on_recalculate: Optional callback when route changes
    
    Returns:
        List of all route states during monitoring
    """
    route_history: list[RouteResult] = [initial_route]
    current_route = initial_route
    start_time = time.time()
    
    while time.time() - start_time < duration_seconds:
        await asyncio.sleep(30)
        
        current_pos = await get_current_position()
        traffic = await get_traffic_updates()
        
        new_route = await recalculate_route_every_30s(
            current_route, current_pos, traffic
        )
        
        if new_route:
            current_route = new_route
            route_history.append(new_route)
            
            if on_recalculate:
                await on_recalculate(new_route)
    
    return route_history


@dataclass
class RouteService:
    """Service wrapper for routing operations."""
    graph_cache: dict[tuple[float, float], nx.MultiDiGraph] = field(default_factory=dict)
    cache_ttl: int = 3600
    cache_timestamps: dict[tuple[float, float], float] = field(default_factory=dict)
    
    async def get_route(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        traffic_weights: dict[int, float] | None = None,
    ) -> RouteResult:
        """Get route with caching."""
        route_dict = await get_fastest_route(origin, destination, traffic_weights)
        return RouteResult(
            route_waypoints=route_dict["route_waypoints"],
            estimated_time_seconds=route_dict["estimated_time_seconds"],
            turns=route_dict["turns"],
            distance_meters=route_dict["distance_meters"],
            has_green_corridor=route_dict["has_green_corridor"],
        )


async def main():
    """Demo function to test routing service."""
    print("Testing Emergency Ambulance Routing Service...")
    
    origin = (40.7128, -74.0060)
    destination = (40.7580, -73.9855)
    
    traffic_weights = {
        12345: 1.5,
        67890: 2.0,
    }
    
    route = await get_fastest_route(origin, destination, traffic_weights)
    
    print(f"\nRoute Found:")
    print(f"  Distance: {route['distance_meters']:.0f} meters")
    print(f"  Estimated Time: {route['estimated_time_seconds']:.1f} seconds")
    print(f"  Waypoints: {len(route['route_waypoints'])}")
    print(f"  Turns: {len(route['turns'])}")
    print(f"  Green Corridor: {route['has_green_corridor']}")
    
    if route["turns"]:
        print("\nFirst 3 maneuvers:")
        for turn in route["turns"][:3]:
            print(f"  {turn['instruction']} at ({turn['lat']:.4f}, {turn['lon']:.4f})")


if __name__ == "__main__":
    asyncio.run(main())
