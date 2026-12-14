def is_inside_rectangle(
    x: float,
    y: float,
    left: float,
    right: float,
    bottom: float,
    top: float,
) -> bool:
    """当前实现使用严格不等号，因此边界点会被判为区域外。"""

    return left < x < right and bottom < y < top


rectangle = (0.0, 10.0, 0.0, 6.0)
test_points = [
    (5.0, 3.0),   # 内部点
    (0.0, 3.0),   # 左边界
    (10.0, 6.0),  # 右上角
]

for point_x, point_y in test_points:
    result = is_inside_rectangle(point_x, point_y, *rectangle)
    print((point_x, point_y), "区域内" if result else "区域外")
