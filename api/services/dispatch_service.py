from ai_modules.dispatch_engine import choose_ambulance
from ai_modules.traffic_mock import get_traffic_delay

async def dispatch_for_call(call_data: dict, ambulances: list[dict]) -> dict:
    result = choose_ambulance(call=call_data, ambulances=ambulances)
    return result

    return get_fastest_route(origin=origin, dest=dest, traffic_weights=traffic_weights)

from ai_modules.routing_service import get_fastest_route

async def resolve_route(origin: tuple[float, float], dest: tuple[float, float], traffic_weights: dict) -> dict:
    return get_fastest_route(origin=origin, dest=dest, traffic_weights=traffic_weights)