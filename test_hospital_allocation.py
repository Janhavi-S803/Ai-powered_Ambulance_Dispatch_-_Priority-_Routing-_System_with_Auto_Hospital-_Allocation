"""Tests for Hospital Auto-Allocation Engine."""
import pytest
from hospital_allocation import (
    PATIENT_TYPES,
    SAMPLE_HOSPITALS,
    SAMPLE_PATIENTS,
    PatientDict,
    RankedHospitalDict,
    compute_hospital_score,
    estimate_eta,
    generate_reason,
    haversine_distance,
    rank_hospitals,
)


class TestHaversineDistance:
    """Tests for distance calculation."""

    def test_same_point_zero_distance(self):
        """Same coordinates should return zero."""
        assert haversine_distance(40.7128, -74.0060, 40.7128, -74.0060) == 0.0

    def test_known_distance_nyc(self):
        """Test with known NYC distance."""
        distance = haversine_distance(40.7128, -74.0060, 40.7580, -73.9855)
        assert 5 < distance < 6

    def test_symmetric_distance(self):
        """Distance should be same both directions."""
        d1 = haversine_distance(40.7128, -74.0060, 40.7580, -73.9855)
        d2 = haversine_distance(40.7580, -73.9855, 40.7128, -74.0060)
        assert abs(d1 - d2) < 0.001


class TestEtaEstimation:
    """Tests for ETA calculation."""

    def test_eta_calculation(self):
        """Test basic ETA calculation."""
        eta = estimate_eta(10.0, avg_speed_kmh=40.0)
        assert eta == 15.0

    def test_zero_distance(self):
        """Zero distance should give zero ETA."""
        assert estimate_eta(0.0) == 0.0


class TestScoreComputation:
    """Tests for hospital score computation."""

    def test_specialty_match_bonus(self):
        """Specialty match should double the score."""
        hospital = SAMPLE_HOSPITALS[0]
        score_with = compute_hospital_score(hospital, "cardiac", 5.0, 1)
        score_without = compute_hospital_score(hospital, "trauma", 5.0, 1)
        assert score_with > score_without

    def test_severity_bonus(self):
        """Higher severity should increase score."""
        hospital = SAMPLE_HOSPITALS[0]
        score_high = compute_hospital_score(hospital, "cardiac", 5.0, 4)
        score_low = compute_hospital_score(hospital, "cardiac", 5.0, 1)
        assert score_high > score_low

    def test_distance_penalty(self):
        """Closer hospitals should score higher."""
        hospital = SAMPLE_HOSPITALS[0]
        score_close = compute_hospital_score(hospital, "cardiac", 1.0, 1)
        score_far = compute_hospital_score(hospital, "cardiac", 10.0, 1)
        assert score_close > score_far


class TestReasonGeneration:
    """Tests for human-readable reason generation."""

    def test_specialty_match_reason(self):
        """Should mention specialist when matched."""
        hospital = SAMPLE_HOSPITALS[0]
        reason = generate_reason(hospital, "cardiac", 10.0)
        assert "cardiology" in reason or "specialist" in reason.lower()

    def test_close_hospital_reason(self):
        """Should mention closeness for nearby hospitals."""
        hospital = SAMPLE_HOSPITALS[4]
        reason = generate_reason(hospital, "trauma", 4.9)
        assert "closest" in reason.lower()


class TestHospitalRanking:
    """Tests for hospital ranking function."""

    def test_returns_correct_count(self):
        """Should return top N hospitals."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, (40.75, -73.99), top_n=3)
        assert len(rankings) == 3

    def test_sorted_by_score(self):
        """Results should be sorted by score descending."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, (40.75, -73.99))
        scores = [r["score"] for r in rankings]
        assert scores == sorted(scores, reverse=True)

    def test_all_results_have_required_fields(self):
        """Each result should have all required fields."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, (40.75, -73.99))
        required_keys = {"hospital_id", "score", "distance_km", "eta_minutes", "reason"}
        for result in rankings:
            assert required_keys.issubset(result.keys())

    def test_eta_related_to_distance(self):
        """ETA should be proportional to distance."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, (40.75, -73.99))
        for result in rankings:
            expected_eta = result["distance_km"] / 40.0 * 60
            assert abs(result["eta_minutes"] - expected_eta) < 0.5

    def test_cardiac_patient_prefers_cardiac_specialists(self):
        """Cardiac patient should rank hospitals with cardiac specialists higher."""
        patient: PatientDict = {"id": "P-TEST", "severity": 3, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS, (40.75, -73.99))
        cardiac_hospitals = [h for h in SAMPLE_HOSPITALS if "cardiac" in h["specialists_on_duty"]]
        cardiac_ids = {h["id"] for h in cardiac_hospitals}
        top_ids = {rankings[0]["hospital_id"], rankings[1]["hospital_id"]}
        assert len(top_ids.intersection(cardiac_ids)) >= 1


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_hospital_list(self):
        """Empty hospital list should return empty results."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, [], (40.75, -73.99))
        assert rankings == []

    def test_single_hospital(self):
        """Single hospital should be returned."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, [SAMPLE_HOSPITALS[0]], (40.75, -73.99))
        assert len(rankings) == 1
        assert rankings[0]["hospital_id"] == SAMPLE_HOSPITALS[0]["id"]

    def test_top_n_larger_than_hospitals(self):
        """Should not return more hospitals than available."""
        patient: PatientDict = {"id": "P-TEST", "severity": 2, "patient_type": "cardiac"}
        rankings = rank_hospitals(patient, SAMPLE_HOSPITALS[:2], (40.75, -73.99), top_n=5)
        assert len(rankings) == 2


class TestSampleData:
    """Tests for sample data consistency."""

    def test_sample_hospitals_have_valid_data(self):
        """All sample hospitals should have valid data."""
        for hospital in SAMPLE_HOSPITALS:
            assert hospital["icu_beds_available"] >= 0
            assert hospital["trauma_beds"] >= 0
            assert hospital["total_capacity"] > 0
            assert isinstance(hospital["specialists_on_duty"], list)
            assert hospital["blood_bank_status"] in ["adequate", "low", "critical"]

    def test_sample_patients_have_valid_data(self):
        """All sample patients should have valid data."""
        for patient in SAMPLE_PATIENTS:
            assert 1 <= patient["severity"] <= 4
            assert patient["patient_type"] in PATIENT_TYPES


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
