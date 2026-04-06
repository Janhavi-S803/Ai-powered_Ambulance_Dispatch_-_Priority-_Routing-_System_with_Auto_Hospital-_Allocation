from fastapi import FastAPI, BackgroundTasks, WebSocket, HTTPException
from pydantic import BaseModel
import asyncio

app = FastAPI(title="Ambulance Dispatch & Routing API")

# Mock AI Module imports (representing the open-code modules)
# import dispatch_engine
# import routing_service
# import hospital_ranking
# import fleet_positioning_ml

# --- Models ---
class EmergencyCall(BaseModel):
    caller_id: str
    latitude: float
    longitude: float
    emergency_type: str
    severity: int

class HospitalStatus(BaseModel):
    hospital_id: str
    available_icu_beds: int
    has_trauma_center: bool

# --- Background Workers (Asyncio / Celery simulacrum) ---
async def run_ai_dispatch_pipeline(call: EmergencyCall):
    """
    Background worker simulating the AI pipeline orchestration.
    In a production system with heavier ML loads, this would be a Celery task.
    """
    print(f"[Dispatch Engine] Analyzing call {call.caller_id}...")
    await asyncio.sleep(0.5) 
    
    print("[Routing Engine] Finding optimal traffic-aware route...")
    await asyncio.sleep(0.5)
    
    print("[Hospital Ranking] Identifying matching trauma center...")
    await asyncio.sleep(0.5)
    
    print(f"[Fleet Positioning] ML suggests pre-positioning backup fleet...")

async def process_rural_sms(phone_number: str, message: str):
    """Handles integration with an external SMS gateway (e.g., Twilio/AWS SNS)"""
    print(f"SMS Backend -> Sending '{message}' to {phone_number}")

async def notify_hospital_prealert(hospital_id: str, case_data: dict):
    """Sends pre-alert payload to the receiving hospital's endpoint"""
    print(f"PreAlert Backend -> Alerting {hospital_id} of incoming case: {case_data}")

# --- REST Endpoints ---

@app.post("/emergency_call")
async def receive_emergency_call(call: EmergencyCall, background_tasks: BackgroundTasks):
    """
    Citizen clicks emergency button
    Captures GPS and triggers the engine.
    """
    # Push the heavy AI orchestration to a background worker
    background_tasks.add_task(run_ai_dispatch_pipeline, call)
    
    return {
        "status": "success", 
        "message": "Emergency response initiated", 
        "session_id": f"sess_{call.caller_id}"
    }

@app.get("/dispatch/{session_id}")
async def get_dispatch_details(session_id: str):
    """Dispatcher/citizen pulls dispatch data"""
    return {"session_id": session_id, "ambulance_id": "amb_004", "eta_minutes": 7}

@app.get("/route/{ambulance_id}")
async def get_route(ambulance_id: str, dest_lat: float, dest_lng: float):
    """Retrieves standard AI-routed geospatial waypoints for ambulance nav sys"""
    return {"route": [[12.9716, 77.5946], [12.9720, 77.5950]]}

@app.get("/hospital_match")
async def match_hospital(severity: int, lat: float, lng: float):
    """Explicit endpoint if dispatch wants to manually override/check hospital matches"""
    return {"matched_hospital": "City Manipal", "distance_km": 2.4}

@app.post("/prealert")
async def trigger_prealert(hospital_id: str, background_tasks: BackgroundTasks):
    """API for ambulance EMT to trigger full hospital prep"""
    case_data = {"condition": "Cardiac arrest", "eta": "5 mins"}
    background_tasks.add_task(notify_hospital_prealert, hospital_id, case_data)
    return {"status": "Pre-alert dispatch queued"}

@app.post("/rural_sms")
async def send_rural_sms(phone_number: str, background_tasks: BackgroundTasks):
    """Fallback capability: SMS alerts where 4G/5G is spotty"""
    message = "Ambulance dispatched. ETA 12 mins. Track: sms-link..."
    background_tasks.add_task(process_rural_sms, phone_number, message)
    return {"status": "SMS queued in worker"}

# --- WebSockets ---

@app.websocket("/ws/tracking/{session_id}")
async def live_tracking_websocket(websocket: WebSocket, session_id: str):
    """
    Real-time telemetry stream.
    Consumed by: Citizen app (Track My Ambulance), Dispatcher map.
    """
    await websocket.accept()
    try:
        # Mock streaming telemetry
        lat, lng = 12.9716, 77.5946
        for step in range(1, 10):
            lat += 0.001
            await websocket.send_json({
                "session_id": session_id,
                "ambulance_id": "amb_004",
                "lat": lat,
                "lng": lng,
                "status": "en_route"
            })
            await asyncio.sleep(2)
    except Exception as e:
        print(f"WS disconnected: {e}")
