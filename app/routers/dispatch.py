from fastapi import APIRouter
from ..models.dtos import DispatchRequest, DispatchResult
import uuid

router = APIRouter(prefix="/dispatch", tags=["Dispatch"])

@router.post("/", response_model=DispatchResult)
async def dispatch_ambulance(request: DispatchRequest):
    """
    Confirms dispatch of an ambulance to an emergency site.
    Triggers dynamic route calculation and hospital ranking.
    """
    # 1. Generate Dispatch UUID
    dispatch_id = f"disp_{uuid.uuid4().hex[:8]}"
    
    # 2. Call ML wrapper services
    # route_data = routing_service.get_fastest_route(...)
    # hospitals = hospital_ranking.rank_hospitals(...)
    # delay = traffic_mock.get_traffic_delay(...)
    
    # Mocked wrapper output
    route_waypoints = [
        {"lat": 12.9716, "lng": 77.5946}, 
        {"lat": 12.9750, "lng": 77.5990}
    ]
    ranked_hospitals = ["hosp_fortis_bgroad", "hosp_manipal_oldairport"]
    eta = 11 # calculated using base distance + traffic delay
    
    return DispatchResult(
        dispatch_id=dispatch_id,
        ambulance_id=request.confirmed_ambulance_id,
        route=route_waypoints,
        hospital_suggestions=ranked_hospitals,
        eta_minutes=eta
    )
