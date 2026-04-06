"""Hospital Auto-Allocation Engine for Emergency Patients."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict


class HospitalDict(TypedDict):
    """Hospital data structure."""
    id: str
    lat: float
    lon: float
    icu_beds_available: int
    trauma_beds: int
    total_capacity: int
    specialists_on_duty: list[str]
    blood_bank_status: str


class PatientDict(TypedDict):
    """Patient data structure."""
    severity: int
    patient_type: str
    id: str


class RankedHospitalDict(TypedDict):
    """Ranked hospital result."""
    hospital_id: str
    score: float
    distance_km: float
    eta_minutes: float
    reason: str


def haversine_distance(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Calculate distance in kilometers between two points."""
    R = 6371.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (math.sin(dlat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def estimate_eta(distance_km: float, avg_speed_kmh: float = 40.0) -> float:
    """Estimate travel time in minutes."""
    return (distance_km / avg_speed_kmh) * 60


def generate_reason(
    hospital: HospitalDict, patient_type: str, distance_km: float
) -> str:
    """Generate human-readable reason for hospital selection."""
    reasons = []

    if hospital["icu_beds_available"] > 0:
        reasons.append(f"{hospital['icu_beds_available']} ICU beds available")

    if hospital["trauma_beds"] > 0:
        reasons.append(f"{hospital['trauma_beds']} trauma beds")

    if patient_type in hospital["specialists_on_duty"]:
        specialty_names = {
            "cardiac": "cardiology",
            "trauma": "trauma surgery",
            "neuro": "neurology",
            "maternity": "obstetrics"
        }
        specialty = specialty_names.get(patient_type, patient_type)
        reasons.append(f"{specialty} specialist on duty")

    if hospital["blood_bank_status"] == "adequate":
        reasons.append("adequate blood supply")

    if distance_km < 5:
        reasons.append("closest hospital")

    return " + ".join(reasons[:3]) if reasons else "Available capacity"


def compute_hospital_score(
    hospital: HospitalDict,
    patient_type: str,
    distance_km: float,
    patient_severity: int,
) -> float:
    """
    Compute composite score for hospital-patient matching.

    Score = distance_score * capacity_score * specialty_match * severity_bonus

    Args:
        hospital: Hospital data
        patient_type: Type of patient emergency
        distance_km: Distance from ambulance to hospital
        patient_severity: Patient severity (1-4, higher = more critical)

    Returns:
        Composite score (higher is better)
    """
    distance_score = 1.0 / (distance_km + 0.1)

    total_beds = hospital["icu_beds_available"] + hospital["trauma_beds"]
    total_capacity = hospital.get("total_capacity", 20)
    capacity_score = (total_beds + 1) / (total_capacity + 1)

    specialty_match = 1.0 if patient_type in hospital["specialists_on_duty"] else 0.5

    severity_bonus = 1.0 + (patient_severity * 0.1)

    score = distance_score * capacity_score * specialty_match * severity_bonus

    return score


def rank_hospitals(
    patient: PatientDict,
    hospitals: list[HospitalDict],
    amb_pos: tuple[float, float],
    top_n: int = 3,
) -> list[RankedHospitalDict]:
    """
    Rank hospitals for patient allocation.

    Args:
        patient: Patient data with severity (1-4) and patient_type
        hospitals: List of available hospitals
        amb_pos: Current ambulance position (lat, lon)
        top_n: Number of top hospitals to return

    Returns:
        List of ranked hospitals with scores, ETA, distance, and reasons
    """
    scored_hospitals: list[tuple[HospitalDict, float, float]] = []

    for hospital in hospitals:
        distance_km = haversine_distance(
            amb_pos[0], amb_pos[1],
            hospital["lat"], hospital["lon"]
        )

        score = compute_hospital_score(
            hospital=hospital,
            patient_type=patient["patient_type"],
            distance_km=distance_km,
            patient_severity=patient["severity"],
        )

        scored_hospitals.append((hospital, score, distance_km))

    scored_hospitals.sort(key=lambda x: x[1], reverse=True)

    ranked: list[RankedHospitalDict] = []
    for hospital, score, distance_km in scored_hospitals[:top_n]:
        ranked.append({
            "hospital_id": hospital["id"],
            "score": round(score, 4),
            "distance_km": round(distance_km, 2),
            "eta_minutes": round(estimate_eta(distance_km), 1),
            "reason": generate_reason(hospital, patient["patient_type"], distance_km),
        })

    return ranked


PATIENT_TYPES = ["cardiac", "trauma", "neuro", "maternity"]

SAMPLE_HOSPITALS: list[HospitalDict] = [
    {
        "id": "H-001",
        "lat": 40.7580,
        "lon": -73.9855,
        "icu_beds_available": 8,
        "trauma_beds": 4,
        "total_capacity": 50,
        "specialists_on_duty": ["cardiac", "neuro"],
        "blood_bank_status": "adequate",
    },
    {
        "id": "H-002",
        "lat": 40.7484,
        "lon": -73.9857,
        "icu_beds_available": 2,
        "trauma_beds": 6,
        "total_capacity": 40,
        "specialists_on_duty": ["trauma", "cardiac"],
        "blood_bank_status": "low",
    },
    {
        "id": "H-003",
        "lat": 40.7614,
        "lon": -73.9776,
        "icu_beds_available": 12,
        "trauma_beds": 2,
        "total_capacity": 60,
        "specialists_on_duty": ["cardiac", "maternity"],
        "blood_bank_status": "adequate",
    },
    {
        "id": "H-004",
        "lat": 40.7282,
        "lon": -73.7949,
        "icu_beds_available": 5,
        "trauma_beds": 3,
        "total_capacity": 35,
        "specialists_on_duty": ["neuro", "maternity"],
        "blood_bank_status": "adequate",
    },
    {
        "id": "H-005",
        "lat": 40.6892,
        "lon": -74.0445,
        "icu_beds_available": 1,
        "trauma_beds": 0,
        "total_capacity": 25,
        "specialists_on_duty": ["maternity"],
        "blood_bank_status": "low",
    },
]

SAMPLE_PATIENTS: list[PatientDict] = [
    {"id": "P-001", "severity": 3, "patient_type": "cardiac"},
    {"id": "P-002", "severity": 4, "patient_type": "trauma"},
    {"id": "P-003", "severity": 2, "patient_type": "neuro"},
    {"id": "P-004", "severity": 1, "patient_type": "maternity"},
]


def main():
    """Demo with sample data."""
    ambulance_pos = (40.7500, -73.9900)

    print("=" * 60)
    print("Hospital Auto-Allocation Engine Demo")
    print("=" * 60)

    for patient in SAMPLE_PATIENTS:
        print(f"\nPatient: {patient['id']} | Type: {patient['patient_type']} | Severity: {patient['severity']}")
        print("-" * 60)

        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, ambulance_pos)

        for rank, result in enumerate(rankings, 1):
            print(f"  #{rank} {result['hospital_id']}")
            print(f"      Score: {result['score']} | Distance: {result['distance_km']} km | ETA: {result['eta_minutes']} min")
            print(f"      Reason: {result['reason']}")


if __name__ == "__main__":
    main()
