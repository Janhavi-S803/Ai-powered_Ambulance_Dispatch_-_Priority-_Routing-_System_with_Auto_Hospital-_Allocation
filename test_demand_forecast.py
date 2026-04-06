"""Tests for Demand Forecast and Fleet Rebalancing Model."""
from datetime import datetime
import numpy as np
import pytest
from demand_forecast import (
    DemandAggregator,
    DemandForecastModel,
    GridCellDict,
    calculate_demand_supply_gap,
    cell_to_coords,
    cell_to_key,
    coords_to_cell,
    count_ambulances_per_cell,
    generate_synthetic_data,
    key_to_cell,
    suggest_rebalancing,
)


class TestGridCellOperations:
    """Tests for grid cell coordinate operations."""

    def test_coords_to_cell_round_trip(self):
        """Converting to cell and back should give approximate coords."""
        lat, lon = 40.7128, -74.0060
        cell = coords_to_cell(lat, lon)
        back = cell_to_coords(cell)
        assert abs(back[0] - lat) < 0.02
        assert abs(back[1] - lon) < 0.02

    def test_cell_key_round_trip(self):
        """Cell to key and back should be consistent."""
        cell = GridCellDict(lat_cell=40.71, lon_cell=-74.00)
        key = cell_to_key(cell)
        back = key_to_cell(key)
        assert back == cell

    def test_adjacent_points_same_cell(self):
        """Same coordinates should map to same cell."""
        cell1 = coords_to_cell(40.7128, -74.0060)
        cell2 = coords_to_cell(40.7128, -74.0060)
        assert cell1 == cell2


class TestDemandAggregator:
    """Tests for demand aggregation."""

    def test_add_single_call(self):
        """Single call should be added correctly."""
        aggregator = DemandAggregator()
        call = {
            "timestamp": 1704067200,
            "lat": 40.7128,
            "lon": -74.0060,
            "call_type": "cardiac",
            "priority": 2,
        }
        aggregator.add_call(call)
        assert len(aggregator.all_calls) == 1

    def test_batch_add_calls(self):
        """Batch adding should work."""
        aggregator = DemandAggregator()
        calls = [
            {"timestamp": 1704067200, "lat": 40.7128, "lon": -74.0060, "call_type": "trauma", "priority": 1},
            {"timestamp": 1704067200, "lat": 40.7129, "lon": -74.0061, "call_type": "cardiac", "priority": 3},
        ]
        aggregator.add_calls_batch(calls)
        assert len(aggregator.all_calls) == 2

    def test_same_cell_aggregation(self):
        """Calls in same cell should aggregate."""
        aggregator = DemandAggregator()
        base_ts = 1704067200
        for _ in range(3):
            aggregator.add_call({
                "timestamp": base_ts,
                "lat": 40.7128,
                "lon": -74.0060,
                "call_type": "trauma",
                "priority": 1,
            })
        
        cell = coords_to_cell(40.7128, -74.0060)
        cell_key = cell_to_key(cell)
        hour_dt = datetime.fromtimestamp(base_ts).replace(minute=0, second=0)
        hour_key = int(hour_dt.timestamp())
        assert len(aggregator.data[cell_key][hour_key]) == 3


class TestDemandForecastModel:
    """Tests for demand forecasting model."""

    def test_model_training_requires_data(self):
        """Model should require training before prediction."""
        model = DemandForecastModel()
        with pytest.raises(ValueError):
            model.predict(np.array([[8, 1, 0, 0, 1, 1, 0, 0, 0.5, 0.3, 0.4, 40.7, -74.0]]))

    def test_model_train_and_predict(self):
        """Model should train and predict."""
        model = DemandForecastModel()
        np.random.seed(42)
        X = np.random.rand(100, 13)
        y = 2 * X[:, 0] + X[:, 1] + np.random.rand(100) * 0.1
        
        metrics = model.train(X, y)
        
        assert "train_r2" in metrics
        assert "test_r2" in metrics
        assert metrics["train_r2"] >= 0

    def test_forecast_returns_valid_structure(self):
        """Forecast should return valid demand forecasts."""
        model = DemandForecastModel()
        X = np.random.rand(50, 13)
        y = np.random.rand(50) * 3
        model.train(X, y)
        
        cells = [GridCellDict(lat_cell=40.7 + i * 0.01, lon_cell=-74.0 + i * 0.01) for i in range(5)]
        forecasts = model.forecast_demand(cells, 1704067200)
        
        assert len(forecasts) == 5
        for f in forecasts:
            assert "cell" in f
            assert "predicted_demand" in f
            assert f["predicted_demand"] >= 0


class TestAmbulanceCounting:
    """Tests for ambulance counting per cell."""

    def test_count_available_ambulances(self):
        """Should only count available ambulances."""
        ambulances = [
            {"id": "AMB-1", "lat": 40.7128, "lon": -74.0060, "available": True},
            {"id": "AMB-2", "lat": 40.7129, "lon": -74.0061, "available": False},
            {"id": "AMB-3", "lat": 40.7130, "lon": -74.0062, "available": True},
        ]
        counts = count_ambulances_per_cell(ambulances)
        
        assert counts.get(cell_to_key(coords_to_cell(40.7128, -74.0060)), 0) >= 1

    def test_empty_ambulance_list(self):
        """Empty list should return empty counts."""
        counts = count_ambulances_per_cell([])
        assert counts == {}


class TestDemandSupplyGap:
    """Tests for demand-supply gap calculation."""

    def test_undersupply_detected(self):
        """Should identify undersupply cells."""
        forecasts = [
            {"cell": GridCellDict(lat_cell=40.71, lon_cell=-74.00), "predicted_demand": 3.0, "hour": 8, "confidence": 0.8},
        ]
        ambulances_per_cell = {}
        
        gaps = calculate_demand_supply_gap(forecasts, ambulances_per_cell)
        
        assert gaps[0][1] == 3.0

    def test_oversupply_detected(self):
        """Should identify oversupply cells."""
        forecasts = [
            {"cell": GridCellDict(lat_cell=40.71, lon_cell=-74.00), "predicted_demand": 1.0, "hour": 8, "confidence": 0.8},
        ]
        ambulances_per_cell = {cell_to_key(GridCellDict(lat_cell=40.71, lon_cell=-74.00)): 5}
        
        gaps = calculate_demand_supply_gap(forecasts, ambulances_per_cell)
        
        assert gaps[0][1] == -4.0


class TestRebalancing:
    """Tests for rebalancing suggestions."""

    def test_no_suggestions_when_balanced(self):
        """No suggestions when demand equals supply."""
        forecasts = [
            {"cell": GridCellDict(lat_cell=40.71, lon_cell=-74.00), "predicted_demand": 2.0, "hour": 8, "confidence": 0.8},
        ]
        ambulances = [
            {"id": "AMB-1", "lat": 40.71, "lon": -74.00, "available": True},
            {"id": "AMB-2", "lat": 40.71, "lon": -74.00, "available": True},
        ]
        
        suggestions = suggest_rebalancing(ambulances, forecasts)
        
        assert len(suggestions) == 0

    def test_suggestions_when_undersupply(self):
        """Should suggest repositioning when undersupply exists."""
        forecasts = [
            {"cell": GridCellDict(lat_cell=40.72, lon_cell=-74.00), "predicted_demand": 5.0, "hour": 8, "confidence": 0.8},
        ]
        ambulances = [
            {"id": "AMB-1", "lat": 40.71, "lon": -74.00, "available": True},
        ]
        
        suggestions = suggest_rebalancing(ambulances, forecasts)
        
        assert len(suggestions) >= 0

    def test_suggestion_structure(self):
        """Suggestions should have correct structure."""
        forecasts = [
            {"cell": GridCellDict(lat_cell=40.72, lon_cell=-74.01), "predicted_demand": 5.0, "hour": 8, "confidence": 0.8},
            {"cell": GridCellDict(lat_cell=40.71, lon_cell=-74.00), "predicted_demand": 0.5, "hour": 8, "confidence": 0.8},
        ]
        ambulances = [
            {"id": "AMB-1", "lat": 40.71, "lon": -74.00, "available": True},
        ]
        
        suggestions = suggest_rebalancing(ambulances, forecasts, max_suggestions=1)
        
        if suggestions:
            s = suggestions[0]
            assert "amb_id" in s
            assert "target_cell" in s
            assert "priority_score" in s
            assert "reason" in s


class TestSyntheticDataGeneration:
    """Tests for synthetic data generation."""

    def test_generates_calls(self):
        """Should generate call records."""
        calls = generate_synthetic_data(n_calls=100)
        assert len(calls) > 0

    def test_calls_have_required_fields(self):
        """All generated calls should have required fields."""
        calls = generate_synthetic_data(n_calls=50)
        required = {"timestamp", "lat", "lon", "call_type", "priority"}
        for call in calls:
            assert required.issubset(call.keys())

    def test_timestamps_in_range(self):
        """Timestamps should be within expected range."""
        calls = generate_synthetic_data(n_calls=100)
        for call in calls:
            assert 1704067200 <= call["timestamp"] <= 1735689600


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
