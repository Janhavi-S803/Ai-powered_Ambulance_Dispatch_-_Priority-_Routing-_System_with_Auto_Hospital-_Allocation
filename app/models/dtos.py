from pydantic import BaseModel
from typing import List, Optional

class EmergencyCallCreate(BaseModel):
    caller_phone: str
    latitude: float
    longitude: float
    emergency_type: str  # e.g., "cardiac", "trauma", "pregnancy"
    severity_level: int  # 1 (low) to 5 (critical)

class EmergencyCallResponse(BaseModel):
    emergency_id: str
    status: str
    best_ambulance_id: Optional[str] = None
    message: str

class DispatchRequest(BaseModel):
    emergency_id: str
    confirmed_ambulance_id: str

class DispatchResult(BaseModel):
    dispatch_id: str
    ambulance_id: str
    route: List[dict] # list of lat/lng waypoints
    hospital_suggestions: List[str]
    eta_minutes: int
