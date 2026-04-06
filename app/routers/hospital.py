from ai_modules.hospital_ranking import rank_hospitals

@app.post("/hospital_match")
async def hospital_match(patient: Patient, amb_pos: tuple[float, float]):
    hospitals = get_hospitals_from_db()  # mock for now
    ranked = rank_hospitals(patient.dict(), hospitals, amb_pos)
    return {"ranked_hospitals": ranked}