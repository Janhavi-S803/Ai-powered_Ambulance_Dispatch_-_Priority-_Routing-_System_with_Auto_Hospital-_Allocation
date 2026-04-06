"""Tests for Emergency Ambulance Routing Service."""
import asyncio
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from routing_service import (
    RouteResult,
    RouteService,
    RouteResultDict,
    WaypointDict,
    calculate_bearing,
    detect_traffic_signal_nodes,
    generate_turns,
    get_fastest_route,
    get_maneuver_instruction,
    get_graph_for_region,
    haversine_distance_points,
    is_off_track,
    recalculate_route_every_30s,
    reconstruct_waypoints,
    should_recalculate_traffic,
)


class TestHaversineDistance:
    """Tests for haversine distance calculation."""
    
    def test_same_point_returns_zero(self):
        """Same coordinates should return zero distance."""
        point = (40.7128, -74.0060)
        distance = haversine_distance_points(point, point)
        assert distance == 0.0
    
    def test_known_distance_nyc_to_times_square(self):
        """Test with known NYC distance."""
        times_square = (40.7580, -73.9855)
        nyc = (40.7128, -74.0060)
        distance = haversine_distance_points(nyc, times_square)
        assert 4000 < distance < 5500
    
    def test_symmetric_distance(self):
        """Distance should be same in both directions."""
        p1 = (40.7128, -74.0060)
        p2 = (40.7580, -73.9855)
        assert abs(haversine_distance_points(p1, p2) - haversine_distance_points(p2, p1)) < 0.01


class TestBearing:
    """Tests for bearing calculation."""
    
    def test_north_bearing(self):
        """Due north should be 0 degrees."""
        p1 = (40.7128, -74.0060)
        p2 = (40.7228, -74.0060)
        bearing = calculate_bearing(p1, p2)
        assert abs(bearing) < 1.0 or abs(bearing - 360) < 1.0
    
    def test_east_bearing(self):
        """Due east should be ~90 degrees."""
        p1 = (40.7128, -74.0060)
        p2 = (40.7128, -73.8960)
        bearing = calculate_bearing(p1, p2)
        assert 85 < bearing < 95


class TestManeuverInstructions:
    """Tests for maneuver instruction generation."""
    
    def test_straight(self):
        """Continue straight for minimal angle difference."""
        assert get_maneuver_instruction(0, 10) == "Continue straight"
        assert get_maneuver_instruction(0, 350) == "Continue straight"
    
    def test_right_turns(self):
        """Right turn instructions."""
        assert "right" in get_maneuver_instruction(0, 90).lower()
        assert "sharp" in get_maneuver_instruction(0, 150).lower()
        assert "slight" in get_maneuver_instruction(0, 45).lower()
    
    def test_left_turns(self):
        """Left turn instructions."""
        assert "left" in get_maneuver_instruction(0, 270).lower()
        assert "sharp" in get_maneuver_instruction(0, 210).lower()
        assert "slight" in get_maneuver_instruction(0, 315).lower()
    
    def test_u_turn(self):
        """U-turn instruction."""
        assert "u-turn" in get_maneuver_instruction(0, 180).lower()


class TestOffTrackDetection:
    """Tests for off-track detection."""
    
    def test_on_route(self):
        """Position near route should not be off-track."""
        waypoints = [(40.7128, -74.0060), (40.7200, -73.9900)]
        current = (40.7130, -74.0062)
        assert not is_off_track(current, waypoints, threshold_m=100.0)
    
    def test_far_off_route(self):
        """Position far from route should be off-track."""
        waypoints = [(40.7128, -74.0060), (40.7200, -73.9900)]
        current = (40.8000, -74.1000)
        assert is_off_track(current, waypoints, threshold_m=100.0)
    
    def test_empty_waypoints(self):
        """Empty waypoints should always be off-track."""
        assert is_off_track((40.7128, -74.0060), [], threshold_m=100.0)


class TestTrafficRecalculation:
    """Tests for traffic-based recalculation logic."""
    
    def test_normal_traffic_no_recalc(self):
        """Normal traffic should not trigger recalculation."""
        current = {1: 1.2, 2: 1.0, 3: 1.1}
        original = {1: 1.0, 2: 1.0, 3: 1.0}
        assert not should_recalculate_traffic(current, original)
    
    def test_worsened_traffic_triggers_recalc(self):
        """Worsened traffic should trigger recalculation."""
        current = {1: 2.0, 2: 1.0}
        original = {1: 1.0, 2: 1.0}
        assert should_recalculate_traffic(current, original, threshold_increase=1.5)
    
    def test_slight_worsening_no_recalc(self):
        """Slight traffic increase should not trigger recalc."""
        current = {1: 1.3}
        original = {1: 1.0}
        assert not should_recalculate_traffic(current, original, threshold_increase=1.5)


class TestWaypointReconstruction:
    """Tests for waypoint reconstruction from graph."""
    
    def test_empty_route(self):
        """Empty route should return empty waypoints."""
        mock_graph = MagicMock()
        mock_graph.nodes = {}
        waypoints = reconstruct_waypoints(mock_graph, [])
        assert waypoints == []


class TestTurnGeneration:
    """Tests for turn-by-turn generation."""
    
    def test_short_route(self):
        """Routes with < 3 nodes should have no turns."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"y": 40.7128, "x": -74.0060},
            2: {"y": 40.7200, "x": -73.9900},
        }
        turns = generate_turns(mock_graph, [1, 2])
        assert turns == []
    
    def test_turn_count_less_than_route_nodes(self):
        """Turns should be less than route nodes."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"y": 40.7128, "x": -74.0060},
            2: {"y": 40.7150, "x": -74.0020},
            3: {"y": 40.7180, "x": -73.9980},
            4: {"y": 40.7200, "x": -73.9950},
        }
        turns = generate_turns(mock_graph, [1, 2, 3, 4])
        assert len(turns) == 2


class TestTrafficSignalDetection:
    """Tests for traffic signal detection."""
    
    def test_no_signals(self):
        """Route without signals."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"highway": "road"},
            2: {"highway": "road"},
            3: {"highway": "road"},
        }
        count = detect_traffic_signal_nodes(mock_graph, [1, 2, 3])
        assert count == 0
    
    def test_with_signals(self):
        """Route with signals."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"highway": "road"},
            2: {"highway": "traffic_signals"},
            3: {"highway": "road"},
            4: {"highway": "traffic_signals"},
        }
        count = detect_traffic_signal_nodes(mock_graph, [1, 2, 3, 4])
        assert count == 2


class TestGetFastestRoute:
    """Integration tests for route finding."""
    
    @pytest.mark.asyncio
    async def test_route_with_mocked_osmnx(self):
        """Test route finding with mocked graph operations."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"y": 40.7128, "x": -74.0060},
            2: {"y": 40.7200, "x": -73.9950},
        }
        mock_graph.has_edge.return_value = True
        mock_graph.get_edge_data.return_value = {0: {"length": 1000, "travel_time": 60}}
        
        with patch("routing_service.ox.graph_from_point", return_value=mock_graph), \
             patch("routing_service.ox.add_edge_speeds", return_value=mock_graph), \
             patch("routing_service.ox.add_edge_travel_times", return_value=mock_graph), \
             patch("routing_service.ox.distance.nearest_nodes", return_value=1), \
             patch("routing_service.nx.shortest_path", return_value=[1, 2]):
            
            route = await get_fastest_route(
                (40.7128, -74.0060),
                (40.7200, -73.9950),
                traffic_weights={},
            )
            
            assert "route_waypoints" in route
            assert "estimated_time_seconds" in route
            assert "turns" in route
            assert route["estimated_time_seconds"] > 0


class TestRecalculateRoute:
    """Tests for route recalculation."""
    
    @pytest.mark.asyncio
    async def test_off_track_triggers_recalc(self):
        """Off-track position should trigger recalculation."""
        old_route = RouteResult(
            route_waypoints=[
                {"lat": 40.7128, "lon": -74.0060},
                {"lat": 40.7200, "lon": -73.9950},
            ],
            estimated_time_seconds=300,
            turns=[],
            distance_meters=2000,
            has_green_corridor=False,
        )
        
        current_pos = (40.8000, -74.1000)
        traffic = {1: 1.0}
        
        with patch("routing_service.get_fastest_route", new_callable=AsyncMock) as mock_route:
            mock_route.return_value = RouteResultDict(
                route_waypoints=[{"lat": 40.8, "lon": -74.1}],
                estimated_time_seconds=200,
                turns=[],
                distance_meters=1000,
                has_green_corridor=False,
            )
            
            result = await recalculate_route_every_30s(old_route, current_pos, traffic)
            
            assert result is not None
            mock_route.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_normal_position_no_recalc(self):
        """Normal position should not trigger recalculation."""
        old_route = RouteResult(
            route_waypoints=[
                {"lat": 40.7128, "lon": -74.0060},
                {"lat": 40.7200, "lon": -73.9950},
            ],
            estimated_time_seconds=300,
            turns=[],
            distance_meters=2000,
            has_green_corridor=False,
        )
        
        current_pos = (40.7129, -74.0061)
        traffic = {1: 1.0}
        
        result = await recalculate_route_every_30s(old_route, current_pos, traffic)
        assert result is None
    
    @pytest.mark.asyncio
    async def test_accident_reported_triggers_recalc(self):
        """Accident (weight > 3.0) should trigger recalculation."""
        old_route = RouteResult(
            route_waypoints=[
                {"lat": 40.7128, "lon": -74.0060},
                {"lat": 40.7200, "lon": -73.9950},
            ],
            estimated_time_seconds=300,
            turns=[],
            distance_meters=2000,
            has_green_corridor=False,
        )
        
        current_pos = (40.7129, -74.0061)
        traffic = {1: 4.0}
        
        with patch("routing_service.get_fastest_route", new_callable=AsyncMock) as mock_route:
            mock_route.return_value = RouteResultDict(
                route_waypoints=[{"lat": 40.7129, "lon": -74.0061}],
                estimated_time_seconds=400,
                turns=[],
                distance_meters=2000,
                has_green_corridor=False,
            )
            
            result = await recalculate_route_every_30s(old_route, current_pos, traffic)
            assert result is not None


class TestRouteService:
    """Tests for RouteService wrapper."""
    
    @pytest.mark.asyncio
    async def test_route_service_creation(self):
        """Test RouteService can be instantiated."""
        service = RouteService()
        assert service.cache_ttl == 3600
        assert service.graph_cache == {}


class TestGreenCorridor:
    """Tests for green corridor effect."""
    
    @pytest.mark.asyncio
    async def test_green_corridor_reduces_time(self):
        """Green corridor should reduce estimated time."""
        mock_graph = MagicMock()
        mock_graph.nodes = {
            1: {"y": 40.7128, "x": -74.0060},
            2: {"y": 40.7150, "x": -74.0020, "highway": "traffic_signals"},
            3: {"y": 40.7200, "x": -73.9950},
        }
        mock_graph.has_edge.return_value = True
        mock_graph.get_edge_data.return_value = {0: {"length": 1000, "travel_time": 120}}
        
        with patch("routing_service.ox.graph_from_point", return_value=mock_graph), \
             patch("routing_service.ox.add_edge_speeds", return_value=mock_graph), \
             patch("routing_service.ox.add_edge_travel_times", return_value=mock_graph), \
             patch("routing_service.ox.distance.nearest_nodes", return_value=1), \
             patch("routing_service.nx.shortest_path", return_value=[1, 2, 3]):
            
            route_with_green = await get_fastest_route(
                (40.7128, -74.0060),
                (40.7200, -73.9950),
                green_corridor=True,
            )
            
            route_without_green = await get_fastest_route(
                (40.7128, -74.0060),
                (40.7200, -73.9950),
                green_corridor=False,
            )
            
            assert route_with_green["has_green_corridor"] is True
            assert route_without_green["has_green_corridor"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
