from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from .routers import emergency_call, dispatch
# from .routers import route, hospital_match, tracking, rural_sms

app = FastAPI(
    title="Bengaluru AI Ambulance Dispatch API",
    description="Orchestration layer for integrating AI models with the Dispatcher Dashboard & Citizen App.",
    version="1.0.0"
)

# Include routers
app.include_router(emergency_call.router, prefix="/api/v1")
app.include_router(dispatch.router, prefix="/api/v1")
# app.include_router(route.router)
# app.include_router(hospital_match.router)
# app.include_router(tracking.router)
# app.include_router(rural_sms.router)

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {"status": "operational", "city": "Bengaluru"}
