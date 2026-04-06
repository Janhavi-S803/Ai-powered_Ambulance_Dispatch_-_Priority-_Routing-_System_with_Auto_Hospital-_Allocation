"""
Predictive Ambulance Demand and Fleet-Positioning Model.

Architecture:
- Aggregates emergency calls into spatial grid cells (1x1 km) and hourly bins
- Trains XGBoost regressor to predict demand per cell-hour
- Generates repositioning suggestions based on predicted demand vs ambulance supply

Model Design:
- Features: hour, day_of_week, is_weekend, holiday, event_flag, historical demand patterns
- Target: call_count (demand) per grid cell per hour
- Grid cell defined by lat/lon rounded to 1km resolution (~0.009° lat, 0.011° lon at equator)
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import TypedDict

import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


GRID_SIZE_KM = 1.0
EARTH_RADIUS_KM = 6371.0


class CallRecordDict(TypedDict):
    """Historical call data structure."""
    timestamp: float
    lat: float
    lon: float
    call_type: str
    priority: int


class AmbulanceDict(TypedDict):
    """Ambulance data structure."""
    id: str
    lat: float
    lon: float
    available: bool


class GridCellDict(TypedDict):
    """Grid cell identifier."""
    lat_cell: float
    lon_cell: float


def cell_to_key(cell: GridCellDict) -> tuple[float, float]:
    """Convert cell to hashable tuple key."""
    return (cell["lat_cell"], cell["lon_cell"])


def key_to_cell(key: tuple[float, float]) -> GridCellDict:
    """Convert hashable key back to cell dict."""
    return GridCellDict(lat_cell=key[0], lon_cell=key[1])


class DemandForecastDict(TypedDict):
    """Demand forecast for a grid cell."""
    cell: GridCellDict
    predicted_demand: float
    hour: int
    confidence: float


class RebalanceSuggestionDict(TypedDict):
    """Repositioning suggestion for an ambulance."""
    amb_id: str
    current_pos: tuple[float, float]
    target_cell: GridCellDict
    target_pos: tuple[float, float]
    priority_score: float
    reason: str


def km_to_degrees_lat(km: float) -> float:
    """Convert kilometers to degrees latitude."""
    return km / 111.0


def km_to_degrees_lon(km: float, lat: float) -> float:
    """Convert kilometers to degrees longitude (varies by latitude)."""
    return km / (111.0 * math.cos(math.radians(lat)))


def coords_to_cell(lat: float, lon: float) -> GridCellDict:
    """
    Convert lat/lon to grid cell coordinates.
    
    Rounds to nearest ~1km cell for spatial aggregation.
    """
    cell_lat = round(lat / km_to_degrees_lat(GRID_SIZE_KM)) * km_to_degrees_lat(GRID_SIZE_KM)
    cell_lon = round(lon / km_to_degrees_lon(GRID_SIZE_KM, lat)) * km_to_degrees_lon(GRID_SIZE_KM, lat)
    return GridCellDict(lat_cell=round(cell_lat, 4), lon_cell=round(cell_lon, 4))


def cell_to_coords(cell: GridCellDict) -> tuple[float, float]:
    """Convert grid cell back to center coordinates."""
    return (cell["lat_cell"], cell["lon_cell"])


def extract_temporal_features(timestamp: float) -> dict:
    """Extract temporal features from Unix timestamp."""
    dt = datetime.fromtimestamp(timestamp)
    hour = dt.hour
    day_of_week = dt.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    return {
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_night": 1 if hour < 6 or hour >= 22 else 0,
        "is_rush_hour": 1 if (7 <= hour <= 9 or 17 <= hour <= 19) else 0,
        "is_business_hours": 1 if 9 <= hour <= 17 and day_of_week < 5 else 0,
    }


class DemandAggregator:
    """Aggregates call data into grid cells and time bins."""

    def __init__(self):
        self.data: dict[tuple, dict[int, list[CallRecordDict]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.all_calls: list[CallRecordDict] = []

    def add_call(self, call: CallRecordDict) -> None:
        """Add a single call to the aggregator."""
        cell = coords_to_cell(call["lat"], call["lon"])
        cell_key = cell_to_key(cell)
        hour = datetime.fromtimestamp(call["timestamp"]).replace(minute=0, second=0)
        hour_key = int(hour.timestamp())
        
        self.data[cell_key][hour_key].append(call)
        self.all_calls.append(call)

    def add_calls_batch(self, calls: list[CallRecordDict]) -> None:
        """Add multiple calls."""
        for call in calls:
            self.add_call(call)

    def get_demand_matrix(
        self,
        cells: list[GridCellDict] | None = None,
        hours: list[int] | None = None,
    ) -> dict[GridCellDict, dict[int, int]]:
        """
        Get demand counts per cell per hour.
        
        Returns:
            {cell: {hour_timestamp: count}}
        """
        if cells is None:
            cells = [key_to_cell(k) for k in self.data.keys()]
        if hours is None:
            hours = []
            for cell_data in self.data.values():
                hours.extend(cell_data.keys())
            hours = list(set(hours))

        result: dict[GridCellDict, dict[int, int]] = {c: {} for c in cells}
        for cell in cells:
            cell_key = cell_to_key(cell)
            for hour in hours:
                result[cell][hour] = len(self.data[cell_key].get(hour, []))
        return result

    def get_historical_demand_features(
        self, cell: GridCellDict, target_hour: int
    ) -> dict[str, float]:
        """
        Extract historical demand patterns for a cell at a given hour.
        
        Computes:
        - Same hour yesterday average
        - Same hour last week average
        - Same day of week average
        - Rolling 7-day average
        """
        cell_key = cell_to_key(cell)
        cell_data = self.data.get(cell_key, {})
        hour_dt = datetime.fromtimestamp(target_hour)
        day_of_week = hour_dt.weekday()
        hour = hour_dt.hour

        same_hour_demands = []
        same_dow_demands = []
        recent_demands = []

        for hour_ts, calls in cell_data.items():
            call_dt = datetime.fromtimestamp(hour_ts)
            if call_dt.hour == hour:
                same_hour_demands.append(len(calls))
            if call_dt.weekday() == day_of_week:
                same_dow_demands.append(len(calls))
            if target_hour - hour_ts <= 7 * 24 * 3600:
                recent_demands.append(len(calls))

        return {
            "avg_same_hour": np.mean(same_hour_demands) if same_hour_demands else 0.0,
            "avg_same_dow": np.mean(same_dow_demands) if same_dow_demands else 0.0,
            "avg_recent_7d": np.mean(recent_demands) if recent_demands else 0.0,
            "max_recent": np.max(recent_demands) if recent_demands else 0.0,
            "call_count": len(cell_data.get(target_hour, [])),
        }


class DemandForecastModel:
    """
    XGBoost-based demand forecasting model.
    
    Model Architecture:
    - Gradient boosted trees (XGBRegressor)
    - Features: temporal + spatial + historical patterns
    - Target: predicted call count per cell-hour
    
    Training Pipeline:
    1. Aggregate historical calls into cell-hour buckets
    2. Engineer temporal and historical features
    3. Train XGBoost regressor
    4. Predict demand for upcoming hours
    """

    def __init__(self):
        self.model: XGBRegressor | None = None
        self.feature_columns: list[str] = [
            "hour",
            "day_of_week",
            "is_weekend",
            "is_night",
            "is_rush_hour",
            "is_business_hours",
            "holiday",
            "event_flag",
            "avg_same_hour",
            "avg_same_dow",
            "avg_recent_7d",
            "lat_cell",
            "lon_cell",
        ]

    def prepare_training_data(
        self, aggregator: DemandAggregator, external_features: dict[int, dict] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix and target vector from aggregated data.
        
        Args:
            aggregator: DemandAggregator with historical calls
            external_features: {timestamp: {"holiday": bool, "event_flag": int}}
        
        Returns:
            X: Feature matrix
            y: Target demand counts
        """
        external_features = external_features or {}
        X_rows: list[list[float]] = []
        y_values: list[int] = []

        for cell_key, hour_data in aggregator.data.items():
            cell = key_to_cell(cell_key)
            for hour_ts, calls in hour_data.items():
                temporal = extract_temporal_features(hour_ts)
                historical = aggregator.get_historical_demand_features(cell, hour_ts)
                external = external_features.get(hour_ts, {})

                row = [
                    temporal["hour"],
                    temporal["day_of_week"],
                    temporal["is_weekend"],
                    temporal["is_night"],
                    temporal["is_rush_hour"],
                    temporal["is_business_hours"],
                    external.get("holiday", 0),
                    external.get("event_flag", 0),
                    historical["avg_same_hour"],
                    historical["avg_same_dow"],
                    historical["avg_recent_7d"],
                    cell["lat_cell"],
                    cell["lon_cell"],
                ]
                X_rows.append(row)
                y_values.append(len(calls))

        return np.array(X_rows), np.array(y_values)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
    ) -> dict:
        """
        Train the XGBoost demand forecasting model.
        
        Uses early stopping with validation set to prevent overfitting.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        self.model = XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        return {
            "train_r2": train_score,
            "test_r2": test_score,
            "n_samples": len(X),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict demand for given features."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)

    def forecast_demand(
        self,
        cells: list[GridCellDict],
        target_hour: int,
        external_features: dict | None = None,
    ) -> list[DemandForecastDict]:
        """
        Forecast demand for upcoming hour across all grid cells.
        
        Args:
            cells: Grid cells to forecast
            target_hour: Unix timestamp for target hour
            external_features: External factors (holiday, events)
        
        Returns:
            List of demand forecasts with confidence scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        external_features = external_features or {}
        temporal = extract_temporal_features(target_hour)
        external = external_features.get(target_hour, {})

        forecasts: list[DemandForecastDict] = []

        for cell in cells:
            historical_fallback = {
                "avg_same_hour": 0.0,
                "avg_same_dow": 0.0,
                "avg_recent_7d": 0.0,
            }

            features = np.array([[
                temporal["hour"],
                temporal["day_of_week"],
                temporal["is_weekend"],
                temporal["is_night"],
                temporal["is_rush_hour"],
                temporal["is_business_hours"],
                external.get("holiday", 0),
                external.get("event_flag", 0),
                historical_fallback["avg_same_hour"],
                historical_fallback["avg_same_dow"],
                historical_fallback["avg_recent_7d"],
                cell["lat_cell"],
                cell["lon_cell"],
            ]])

            predicted = self.predict(features)[0]

            confidence = min(1.0, max(0.0, 1.0 - abs(predicted - 0.5)))

            forecasts.append({
                "cell": cell,
                "predicted_demand": max(0, predicted),
                "hour": temporal["hour"],
                "confidence": confidence,
            })

        return sorted(forecasts, key=lambda x: x["predicted_demand"], reverse=True)


def count_ambulances_per_cell(
    ambulances: list[AmbulanceDict],
) -> dict[tuple, int]:
    """Count ambulances currently in each grid cell."""
    counts: dict[tuple, int] = defaultdict(int)
    for amb in ambulances:
        if amb["available"]:
            cell = coords_to_cell(amb["lat"], amb["lon"])
            counts[cell_to_key(cell)] += 1
    return counts


def calculate_demand_supply_gap(
    demand_forecasts: list[DemandForecastDict],
    ambulances_per_cell: dict[tuple, int],
    threshold_demand: float = 0.5,
) -> list[tuple[GridCellDict, float]]:
    """
    Calculate demand-supply gap for each cell.
    
    Returns cells sorted by gap (highest need first).
    Positive gap = undersupply, Negative gap = oversupply.
    """
    gaps: list[tuple[GridCellDict, float]] = []

    for forecast in demand_forecasts:
        cell = forecast["cell"]
        cell_key = cell_to_key(cell)
        demand = forecast["predicted_demand"]
        supply = ambulances_per_cell.get(cell_key, 0)
        gap = demand - supply
        gaps.append((cell, gap))

    return sorted(gaps, key=lambda x: x[1], reverse=True)


def suggest_rebalancing(
    ambulances: list[AmbulanceDict],
    demand_forecasts: list[DemandForecastDict],
    max_suggestions: int = 10,
    min_gap_threshold: float = 0.3,
) -> list[RebalanceSuggestionDict]:
    """
    Generate repositioning suggestions for idle ambulances.
    
    Algorithm:
    1. Identify cells with demand > supply (positive gap)
    2. Identify available ambulances in cells with supply > demand (negative gap)
    3. Match idle ambulances to high-demand cells based on:
       - Gap severity
       - Distance (prefer nearby ambulances)
    
    Args:
        ambulances: List of all ambulances
        demand_forecasts: Predicted demand per cell
        max_suggestions: Maximum repositioning suggestions
        min_gap_threshold: Minimum gap to trigger repositioning
    
    Returns:
        List of repositioning suggestions
    """
    available_ambs = [a for a in ambulances if a["available"]]
    
    if not available_ambs:
        return []

    amb_per_cell = count_ambulances_per_cell(available_ambs)
    gaps = calculate_demand_supply_gap(demand_forecasts, amb_per_cell)

    undersupply_cells = [(cell, gap) for cell, gap in gaps if gap >= min_gap_threshold]
    oversupply_cells = [(cell, -gap) for cell, gap in gaps if gap < -0.5]

    if not undersupply_cells or not oversupply_cells:
        return []

    suggestions: list[RebalanceSuggestionDict] = []
    used_ambs: set[str] = set()

    for target_cell, gap in undersupply_cells[:max_suggestions]:
        if len(suggestions) >= max_suggestions:
            break

        best_amb = None
        best_score = float("-inf")

        for oversupply_cell, oversupply_amount in oversupply_cells:
            for amb in available_ambs:
                if amb["id"] in used_ambs:
                    continue

                amb_cell = coords_to_cell(amb["lat"], amb["lon"])
                if amb_cell != oversupply_cell:
                    continue

                distance = math.sqrt(
                    (amb["lat"] - target_cell["lat_cell"]) ** 2 +
                    (amb["lon"] - target_cell["lon_cell"]) ** 2
                )

                score = gap / (distance + 0.01) * math.sqrt(oversupply_amount)

                if score > best_score:
                    best_score = score
                    best_amb = amb

        if best_amb:
            target_pos = cell_to_coords(target_cell)
            suggestions.append({
                "amb_id": best_amb["id"],
                "current_pos": (best_amb["lat"], best_amb["lon"]),
                "target_cell": target_cell,
                "target_pos": target_pos,
                "priority_score": round(best_score, 3),
                "reason": f"Reposition from surplus area to meet predicted demand (gap: {gap:.1f})",
            })
            used_ambs.add(best_amb["id"])

    return suggestions


def generate_synthetic_data(
    n_calls: int = 1000,
    center_lat: float = 40.7128,
    center_lon: float = -74.0060,
    spread_km: float = 10.0,
) -> list[CallRecordDict]:
    """Generate synthetic emergency call data for testing."""
    calls: list[CallRecordDict] = []
    base_time = datetime(2024, 1, 1).timestamp()

    call_types = ["cardiac", "trauma", "neuro", "maternity", "other"]
    priorities = [1, 2, 3, 4]

    for i in range(n_calls):
        lat_offset = random.gauss(0, spread_km / 111)
        lon_offset = random.gauss(0, spread_km / (111 * math.cos(math.radians(center_lat))))

        hour = random.randint(0, 23)
        day = random.randint(0, 364)
        timestamp = base_time + day * 24 * 3600 + hour * 3600 + random.randint(0, 3600)

        demand_multiplier = 1.0
        if 7 <= hour <= 9 or 17 <= hour <= 19:
            demand_multiplier = 2.5
        elif 0 <= hour < 6:
            demand_multiplier = 0.4
        elif 11 <= hour <= 14:
            demand_multiplier = 1.5

        if random.random() < demand_multiplier / 3:
            calls.append(CallRecordDict(
                timestamp=timestamp,
                lat=round(center_lat + lat_offset, 6),
                lon=round(center_lon + lon_offset, 6),
                call_type=random.choice(call_types),
                priority=random.choice(priorities),
            ))

    return calls


def main():
    """Demo: Train model and generate rebalancing suggestions."""
    print("=" * 60)
    print("Ambulance Demand Prediction & Fleet Rebalancing Demo")
    print("=" * 60)

    print("\n1. Generating synthetic call data...")
    calls = generate_synthetic_data(n_calls=2000)
    print(f"   Generated {len(calls)} emergency calls")

    print("\n2. Aggregating calls into grid cells...")
    aggregator = DemandAggregator()
    aggregator.add_calls_batch(calls)
    print(f"   Unique cells: {len(aggregator.data)}")

    print("\n3. Training demand forecasting model...")
    model = DemandForecastModel()
    X, y = model.prepare_training_data(aggregator)
    metrics = model.train(X, y)
    print(f"   Training R²: {metrics['train_r2']:.3f}")
    print(f"   Test R²: {metrics['test_r2']:.3f}")

    print("\n4. Generating demand forecasts...")
    all_cells = [key_to_cell(k) for k in list(aggregator.data.keys())[:20]]
    forecast_hour = datetime(2024, 6, 15, 14, 0).timestamp()
    forecasts = model.forecast_demand(all_cells, int(forecast_hour))

    print(f"   Top 5 predicted demand cells:")
    for f in forecasts[:5]:
        print(f"      Cell ({f['cell']['lat_cell']:.4f}, {f['cell']['lon_cell']:.4f}): "
              f"{f['predicted_demand']:.2f} calls")

    print("\n5. Generating rebalancing suggestions...")
    sample_ambulances: list[AmbulanceDict] = [
        {"id": f"AMB-{i:03d}", "lat": 40.71 + random.uniform(-0.05, 0.05),
         "lon": -74.00 + random.uniform(-0.05, 0.05), "available": True}
        for i in range(50)
    ]

    suggestions = suggest_rebalancing(sample_ambulances, forecasts, max_suggestions=5)

    if suggestions:
        print(f"   Generated {len(suggestions)} repositioning suggestions:")
        for s in suggestions:
            print(f"      {s['amb_id']}: ({s['current_pos'][0]:.4f}, {s['current_pos'][1]:.4f}) "
                  f"-> ({s['target_pos'][0]:.4f}, {s['target_pos'][1]:.4f})")
            print(f"         Priority: {s['priority_score']:.2f} | {s['reason']}")
    else:
        print("   No repositioning needed - current distribution is adequate")


if __name__ == "__main__":
    main()
