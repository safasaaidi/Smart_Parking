from smart_parking.common.models import OccupancyResult, Space

def test_space_model():
    space = Space("P01", [(0, 0), (10, 0), (10, 10), (0, 10)])
    assert space.space_id == "P01"
    assert space.available is True

def test_occupancy_result_model():
    result = OccupancyResult("P01", "free")
    assert result.status == "free"
