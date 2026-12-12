"""多源数据级联融合的震源投放决策（不包含分割网络）。

实现论文中的前三阶段硬约束：
1. DEM 100 m 邻域平均坡度；
2. 土壤栅格 100 m 邻域多数投票；
3. RGB 图像 ExG + Otsu 植被覆盖率。

核心算法只依赖 NumPy。读取真实 GeoTIFF 需要可选依赖 rasterio；读取 JPG/PNG
需要 OpenCV 或 Pillow。执行 ``python choose_all_target.py --demo`` 可直接运行内置
合成场景，不需要任何外部数据。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .soil_catalog import CLASSES, TARGET_CODES, CATALOG_VERSION, RULE_VERSION, map_raw_soil


class StageStatus(str, Enum):
    """单级闸门状态。"""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class DecisionConfig:
    """级联决策阈值。边界采用论文中的严格“小于”。"""

    query_radius_m: float = 100.0
    max_slope_deg: float = 10.0
    max_vegetation_cover: float = 0.60
    target_soil_codes: Tuple[int, ...] = TARGET_CODES
    soil_rule: str = "strict_majority"
    soil_nodata_values: Tuple[float, ...] = (255.0,)
    min_valid_dem_pixels: int = 9
    min_valid_soil_pixels: int = 1
    min_soil_dominant_ratio: float = 0.0
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if self.soil_rule not in ("strict_majority", "plurality"):
            raise ValueError("soil_rule 必须为 strict_majority 或 plurality")
        if tuple(self.target_soil_codes) != TARGET_CODES:
            raise ValueError("Table 1 白名单由 soil_catalog.json 固定，不支持旧版范围或配置覆盖")
        if self.query_radius_m <= 0:
            raise ValueError("query_radius_m 必须大于 0")
        if not 0 < self.max_slope_deg <= 90:
            raise ValueError("max_slope_deg 必须在 (0, 90] 内")
        if not 0 <= self.max_vegetation_cover <= 1:
            raise ValueError("max_vegetation_cover 必须在 [0, 1] 内")
        if not 0 <= self.min_soil_dominant_ratio <= 1:
            raise ValueError("min_soil_dominant_ratio 必须在 [0, 1] 内")
        if self.min_valid_dem_pixels < 1 or self.min_valid_soil_pixels < 1:
            raise ValueError("最少有效像素数必须大于 0")


@dataclass
class RasterWindow:
    """一个带物理像元尺寸的栅格窗口。"""

    data: np.ndarray
    pixel_size_x_m: float
    pixel_size_y_m: float
    nodata: Optional[float] = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        if self.data.ndim != 2:
            raise ValueError("栅格窗口必须是二维数组")
        if self.pixel_size_x_m <= 0 or self.pixel_size_y_m <= 0:
            raise ValueError("像元物理尺寸必须大于 0")


@dataclass
class StageResult:
    name: str
    status: StageStatus
    value: Optional[float] = None
    threshold: Optional[float] = None
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == StageStatus.PASS


@dataclass
class DecisionResult:
    is_target_area: bool
    longitude: float
    latitude: float
    stages: List[StageResult]
    stopped_at: Optional[str]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        for stage in result["stages"]:
            stage["status"] = stage["status"].value
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


SOIL_TYPES: Dict[int, Tuple[str, str]] = {
    code: (entry["name"], entry["engineering_group_name"]) for code, entry in CLASSES.items()
}


class DataSource:
    """DEM/土壤数据源接口。自定义数据源只需实现下面两个方法。"""

    def get_dem_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        raise NotImplementedError

    def get_soil_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        raise NotImplementedError


class ArrayDataSource(DataSource):
    """内存数组数据源，适合测试、离线验证或上游已裁剪好的窗口。"""

    def __init__(self, dem: RasterWindow, soil: RasterWindow) -> None:
        self.dem = dem
        self.soil = soil

    def get_dem_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        return self.dem

    def get_soil_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        return self.soil


@dataclass(frozen=True)
class DemRasterSpec:
    path: str
    bbox_wgs84: Tuple[float, float, float, float]
    name: str = "DEM"

    def contains(self, lon: float, lat: float) -> bool:
        west, south, east, north = self.bbox_wgs84
        return west <= lon <= east and south <= lat <= north


class RasterioDataSource(DataSource):
    """真实 GeoTIFF 数据源。rasterio 在实例化时才会导入。"""

    def __init__(self, dem_rasters: Sequence[DemRasterSpec], soil_raster_path: str,
                 soil_source_id: Optional[str] = None) -> None:
        if not dem_rasters:
            raise ValueError("至少需要配置一个 DEM")
        self.dem_rasters = list(dem_rasters)
        self.soil_raster_path = soil_raster_path
        self.soil_source_id = soil_source_id
        try:
            import rasterio  # type: ignore
            from rasterio import warp, windows  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "真实 GeoTIFF 模式需要 rasterio，请执行：pip install rasterio"
            ) from exc
        self._rasterio = rasterio
        self._warp = warp
        self._windows = windows

    def get_dem_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        matches = [item for item in self.dem_rasters if item.contains(lon, lat)]
        if not matches:
            raise ValueError(f"坐标 ({lon}, {lat}) 不在任何 DEM 的 bbox 内")
        spec = matches[0]
        return self._read_window(spec.path, lon, lat, radius_m, spec.name)

    def get_soil_window(self, lon: float, lat: float, radius_m: float) -> RasterWindow:
        if self.soil_source_id is None:
            raise ValueError("真实土壤栅格需要 soil_source_id，不能将原始 Value 当作内部编码")
        window = self._read_window(self.soil_raster_path, lon, lat, radius_m, "soil")
        data = map_raw_soil(window.data, self.soil_source_id, window.nodata)
        return RasterWindow(data, window.pixel_size_x_m, window.pixel_size_y_m,
                            nodata=255, source=f"mapped:{self.soil_source_id}")

    def _read_window(
        self, path: str, lon: float, lat: float, radius_m: float, source_name: str
    ) -> RasterWindow:
        rasterio = self._rasterio
        if not os.path.isfile(path):
            raise FileNotFoundError(f"栅格文件不存在：{path}")

        with rasterio.Env(GDAL_CACHEMAX=256):
            with rasterio.open(path, sharing=False) as src:
                if src.crs is None:
                    raise ValueError(f"栅格缺少 CRS：{path}")
                xs, ys = self._warp.transform("EPSG:4326", src.crs, [lon], [lat])
                x, y = float(xs[0]), float(ys[0])

                if src.crs.is_geographic:
                    cos_lat = max(abs(math.cos(math.radians(lat))), 1e-6)
                    x_m_per_unit = 111_320.0 * cos_lat
                    y_m_per_unit = 110_574.0
                else:
                    factor = src.crs.linear_units_factor
                    meters_per_unit = float(factor[1] if isinstance(factor, tuple) else factor)
                    x_m_per_unit = y_m_per_unit = meters_per_unit

                radius_x = radius_m / x_m_per_unit
                radius_y = radius_m / y_m_per_unit
                window = self._windows.from_bounds(
                    x - radius_x,
                    y - radius_y,
                    x + radius_x,
                    y + radius_y,
                    transform=src.transform,
                ).round_offsets().round_lengths()
                if window.width < 1 or window.height < 1:
                    raise ValueError(f"查询窗口为空：{source_name}")

                fill_value = src.nodata if src.nodata is not None else np.nan
                data = src.read(1, window=window, boundless=True, fill_value=fill_value)
                pixel_x_m = abs(float(src.transform.a)) * x_m_per_unit
                pixel_y_m = abs(float(src.transform.e)) * y_m_per_unit
                return RasterWindow(
                    data=data,
                    pixel_size_x_m=pixel_x_m,
                    pixel_size_y_m=pixel_y_m,
                    nodata=src.nodata,
                    source=f"{source_name}:{path}",
                )


def _valid_numeric_mask(data: np.ndarray, nodata_values: Iterable[Optional[float]]) -> np.ndarray:
    mask = np.isfinite(data)
    for nodata in nodata_values:
        if nodata is None or (isinstance(nodata, float) and math.isnan(nodata)):
            continue
        mask &= data != nodata
    return mask


def evaluate_slope(window: RasterWindow, config: DecisionConfig) -> StageResult:
    """以 x/y 方向真实像元尺寸计算平均坡度。"""

    data = window.data.astype(np.float64, copy=False)
    valid = _valid_numeric_mask(data, (window.nodata,))
    valid_count = int(valid.sum())
    details: Dict[str, Any] = {
        "source": window.source,
        "valid_pixels": valid_count,
        "total_pixels": int(data.size),
        "pixel_size_m": [window.pixel_size_x_m, window.pixel_size_y_m],
        "gradient_flat_indices": [],
    }
    if valid_count < config.min_valid_dem_pixels:
        return StageResult(
            "slope", StageStatus.ERROR, message="有效 DEM 像素不足", details=details
        )

    # 先用有效像素均值填充少量空洞，避免 np.gradient 将 nodata 传播到邻域。
    filled = np.where(valid, data, float(data[valid].mean()))
    grad_y, grad_x = np.gradient(
        filled, window.pixel_size_y_m, window.pixel_size_x_m
    )
    slope_deg = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    # 只有中心像素及其四邻域均有效时才纳入坡度统计。
    gradient_valid = valid.copy()
    if min(valid.shape) >= 3:
        neighbor_valid = valid.copy()
        neighbor_valid[1:, :] &= valid[:-1, :]
        neighbor_valid[:-1, :] &= valid[1:, :]
        neighbor_valid[:, 1:] &= valid[:, :-1]
        neighbor_valid[:, :-1] &= valid[:, 1:]
        gradient_valid = neighbor_valid
    slopes = slope_deg[gradient_valid]
    if slopes.size == 0:
        return StageResult(
            "slope", StageStatus.ERROR, message="没有可用于梯度计算的连续 DEM 像素", details=details
        )

    average = float(slopes.mean())
    maximum = float(slopes.max())
    passed = average < config.max_slope_deg
    details.update({"max_slope_deg": round(maximum, 6), "gradient_pixels": int(slopes.size),
                    "mean_slope_deg_unrounded": average,
                    "gradient_flat_indices": np.flatnonzero(gradient_valid).tolist()})
    return StageResult(
        name="slope",
        status=StageStatus.PASS if passed else StageStatus.FAIL,
        value=round(average, 6),
        threshold=config.max_slope_deg,
        message=(
            f"平均坡度 {average:.3f}° < {config.max_slope_deg:.3f}°"
            if passed
            else f"平均坡度 {average:.3f}° >= {config.max_slope_deg:.3f}°"
        ),
        details=details,
    )


def evaluate_soil(window: RasterWindow, config: DecisionConfig) -> StageResult:
    """Table 1 亚类投票；主规则严格过半，plurality 仅供配对对照。"""
    data = window.data.astype(np.float64, copy=False)
    valid_mask = _valid_numeric_mask(data, (window.nodata,) + tuple(config.soil_nodata_values))
    values = data[valid_mask]
    details: Dict[str, Any] = {
        "source": window.source, "valid_pixels": int(values.size), "total_pixels": int(data.size),
        "catalog_version": CATALOG_VERSION,
        "rule_version": RULE_VERSION if config.soil_rule == "strict_majority" else "plurality_v1",
        "dominant_code": None, "dominant_name": None, "category": None,
        "leading_code": None, "dominant_ratio": None, "rejection_reason": "",
    }
    def error(reason, message):
        details["rejection_reason"] = reason
        return StageResult("soil", StageStatus.ERROR, message=message, details=details)
    if values.size < config.min_valid_soil_pixels:
        return error("input_unavailable", "有效土壤像元不足")
    if np.any(values != np.floor(values)):
        return error("non_integer_code", "土壤包含非整数编码")
    unknown = np.unique(values[~np.isin(values, list(CLASSES))])
    if unknown.size:
        details["unknown_codes"] = unknown.tolist()
        return error("unknown_code", "存在未知或未经核验的土壤编码")
    codes, counts = np.unique(values.astype(np.int32), return_counts=True)
    winner = int(np.flatnonzero(counts == counts.max())[0])
    code, count = int(codes[winner]), int(counts[winner])
    ratio = count / int(values.size)
    strict = 2 * count > values.size
    details.update(leading_code=code, leading_name=CLASSES[code]["name"], dominant_count=count,
                   dominant_ratio=round(ratio, 6), has_strict_majority=bool(strict),
                   tied_leaders=int(np.sum(counts == count)),
                   histogram={str(int(k)): int(v) for k, v in zip(codes, counts)})
    has_dominant = strict or config.soil_rule == "plurality"
    if has_dominant:
        details.update(dominant_code=code, dominant_name=CLASSES[code]["name"],
                       category=CLASSES[code]["engineering_group_name"])
    if not has_dominant:
        reason = "no_strict_majority"
    elif code not in config.target_soil_codes:
        reason = "non_whitelist_dominant"
    elif ratio < config.min_soil_dominant_ratio:
        reason = "below_configured_ratio"
    else:
        reason = ""
    details["rejection_reason"] = reason
    return StageResult("soil", StageStatus.FAIL if reason else StageStatus.PASS,
                       value=round(ratio, 6),
                       threshold=max(.5 if config.soil_rule == "strict_majority" else 0.,
                                     config.min_soil_dominant_ratio),
                       message=f"{CLASSES[code]['name']}: {count}/{values.size}; {reason or 'pass'}",
                       details=details)


def load_rgb_image(path: Union[str, os.PathLike]) -> np.ndarray:
    """使用已安装的 OpenCV 或 Pillow 读取 RGB 图像。"""

    image_path = str(path)
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"图像不存在：{image_path}")
    try:
        import cv2  # type: ignore

        bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV 无法解码图像：{image_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        try:
            from PIL import Image  # type: ignore

            with Image.open(image_path) as image:
                return np.asarray(image.convert("RGB"))
        except ImportError as exc:
            raise RuntimeError(
                "读取 JPG/PNG 需要 opencv-python 或 Pillow；也可以直接传入 RGB NumPy 数组"
            ) from exc


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """返回浮点数组的大津阈值；常量数组回退到该常量值。"""

    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        raise ValueError("Otsu 输入没有有效值")
    low, high = float(flat.min()), float(flat.max())
    if math.isclose(low, high, rel_tol=0.0, abs_tol=1e-12):
        return low
    hist, edges = np.histogram(flat, bins=bins, range=(low, high))
    centers = (edges[:-1] + edges[1:]) / 2.0
    weight_left = np.cumsum(hist).astype(np.float64)
    weight_right = flat.size - weight_left
    sum_left = np.cumsum(hist * centers)
    total_sum = float(sum_left[-1])
    valid = (weight_left > 0) & (weight_right > 0)
    variance = np.full(hist.shape, -1.0, dtype=np.float64)
    mean_left = np.zeros(hist.shape, dtype=np.float64)
    mean_right = np.zeros(hist.shape, dtype=np.float64)
    mean_left[valid] = sum_left[valid] / weight_left[valid]
    mean_right[valid] = (total_sum - sum_left[valid]) / weight_right[valid]
    variance[valid] = (
        weight_left[valid]
        * weight_right[valid]
        * np.square(mean_left[valid] - mean_right[valid])
    )
    return float(centers[int(np.argmax(variance))])


def evaluate_vegetation(
    image: Union[np.ndarray, str, os.PathLike], config: DecisionConfig
) -> StageResult:
    """用归一化 ExG 和 Otsu 估算可见光植被覆盖率。"""

    rgb = load_rgb_image(image) if isinstance(image, (str, os.PathLike)) else np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return StageResult(
            "vegetation", StageStatus.ERROR, message="RGB 图像必须为 H×W×3 数组"
        )
    rgb = rgb[:, :, :3].astype(np.float64)
    if rgb.size == 0 or not np.all(np.isfinite(rgb)):
        return StageResult(
            "vegetation", StageStatus.ERROR, message="RGB 图像为空或包含非有限值"
        )

    channel_sum = rgb.sum(axis=2)
    valid = channel_sum > 0
    if not np.any(valid):
        return StageResult(
            "vegetation", StageStatus.ERROR, message="RGB 图像全黑，无法计算归一化 ExG"
        )
    normalized = np.divide(
        rgb,
        channel_sum[:, :, None],
        out=np.zeros_like(rgb),
        where=channel_sum[:, :, None] > 0,
    )
    exg = 2.0 * normalized[:, :, 1] - normalized[:, :, 0] - normalized[:, :, 2]
    threshold = otsu_threshold(exg[valid])
    # Otsu 在纯背景图或阈值为负时可能把中性地物算成植被；ExG>0 是物理下限。
    effective_threshold = max(threshold, 0.0)
    vegetation_mask = valid & (exg > effective_threshold)
    cover = float(vegetation_mask.sum() / valid.sum())
    passed = cover < config.max_vegetation_cover
    return StageResult(
        "vegetation",
        StageStatus.PASS if passed else StageStatus.FAIL,
        value=round(cover, 6),
        threshold=config.max_vegetation_cover,
        message=(
            f"植被覆盖率 {cover:.1%} < {config.max_vegetation_cover:.1%}"
            if passed
            else f"植被覆盖率 {cover:.1%} >= {config.max_vegetation_cover:.1%}"
        ),
        details={
            "image_shape": list(rgb.shape),
            "valid_pixels": int(valid.sum()),
            "otsu_threshold": round(threshold, 8),
            "effective_threshold": round(effective_threshold, 8),
            "method": "normalized ExG + Otsu",
        },
    )


class CascadeDecisionEngine:
    """按坡度→土壤→植被顺序执行，失败即短路。"""

    STAGE_NAMES = ("slope", "soil", "vegetation")

    def __init__(self, data_source: DataSource, config: Optional[DecisionConfig] = None) -> None:
        self.data_source = data_source
        self.config = config or DecisionConfig()

    def decide(
        self,
        longitude: float,
        latitude: float,
        image: Union[np.ndarray, str, os.PathLike],
    ) -> DecisionResult:
        if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
            raise ValueError("经纬度范围无效")

        stages: List[StageResult] = []
        operations = (
            (
                "slope",
                lambda: evaluate_slope(
                    self.data_source.get_dem_window(
                        longitude, latitude, self.config.query_radius_m
                    ),
                    self.config,
                ),
            ),
            (
                "soil",
                lambda: evaluate_soil(
                    self.data_source.get_soil_window(
                        longitude, latitude, self.config.query_radius_m
                    ),
                    self.config,
                ),
            ),
            ("vegetation", lambda: evaluate_vegetation(image, self.config)),
        )

        stopped_at: Optional[str] = None
        for index, (name, operation) in enumerate(operations):
            try:
                stage = operation()
            except Exception as exc:  # 数据/IO 错误转成结构化结果，避免程序崩溃。
                stage = StageResult(name, StageStatus.ERROR, message=f"{type(exc).__name__}: {exc}")
            stages.append(stage)
            should_stop = stage.status == StageStatus.FAIL or (
                stage.status == StageStatus.ERROR and self.config.fail_closed
            )
            if should_stop:
                stopped_at = name
                for skipped_name, _ in operations[index + 1 :]:
                    stages.append(
                        StageResult(
                            skipped_name,
                            StageStatus.SKIPPED,
                            message=f"因上游 {name} 闸门未通过而跳过",
                        )
                    )
                break

        accepted_statuses = (
            {StageStatus.PASS}
            if self.config.fail_closed
            else {StageStatus.PASS, StageStatus.ERROR}
        )
        is_target = len(stages) == 3 and all(
            stage.status in accepted_statuses for stage in stages
        )
        return DecisionResult(
            is_target_area=is_target,
            longitude=float(longitude),
            latitude=float(latitude),
            stages=stages,
            stopped_at=stopped_at,
            message="符合震源投放条件" if is_target else "不符合震源投放条件",
        )


def _plane_dem(size: int, pixel_m: float, slope_deg: float) -> RasterWindow:
    rise_per_m = math.tan(math.radians(slope_deg))
    x = np.arange(size, dtype=np.float64) * pixel_m
    data = np.tile(x * rise_per_m, (size, 1))
    return RasterWindow(data, pixel_m, pixel_m, source=f"synthetic-{slope_deg}deg")


def _soil_window(code: int, size: int = 7) -> RasterWindow:
    return RasterWindow(
        np.full((size, size), code, dtype=np.int32), 30.0, 30.0, nodata=255, source="synthetic-soil"
    )


def _vegetation_image(cover: float, height: int = 100, width: int = 100) -> np.ndarray:
    if not 0 <= cover <= 1:
        raise ValueError("cover 必须在 [0, 1] 内")
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = (150, 110, 70)  # 裸土：ExG < 0
    vegetation_pixels = int(round(height * width * cover))
    image.reshape(-1, 3)[:vegetation_pixels] = (35, 180, 45)  # 植被：ExG > 0
    return image


def build_demo_cases() -> List[Tuple[str, CascadeDecisionEngine, np.ndarray]]:
    """八组覆盖主要边界/故障路径的合成验证数据。"""

    config = DecisionConfig()
    cases: List[Tuple[str, CascadeDecisionEngine, np.ndarray]] = []

    def add(name: str, slope: float, soil_code: int, vegetation: float) -> None:
        source = ArrayDataSource(_plane_dem(21, 10.0, slope), _soil_window(soil_code))
        cases.append((name, CascadeDecisionEngine(source, config), _vegetation_image(vegetation)))

    add("全部通过", 4.0, 101, 0.20)
    add("接近坡度上限但通过", 9.9, 201, 0.59)
    add("坡度超限并短路", 15.0, 101, 0.10)
    add("土壤类型不合格", 3.0, 1001, 0.10)
    add("植被覆盖超限", 3.0, 301, 0.75)
    add("砂土+低植被", 1.0, 101, 0.05)
    add("粘土+中植被", 6.0, 226, 0.45)
    add("砾石+无植被", 8.0, 309, 0.00)
    return cases


def run_demo() -> int:
    print("多源级联决策内置测试数据（不包含分割网络）")
    print("=" * 72)
    for index, (name, engine, image) in enumerate(build_demo_cases(), 1):
        result = engine.decide(116.4, 39.9, image)
        status_text = "通过" if result.is_target_area else "拒绝"
        stage_text = ", ".join(f"{s.name}={s.status.value}" for s in result.stages)
        print(f"{index:02d}. {name:<20} -> {status_text:<4} | {stage_text}")
    return 0


def load_production_config(path: Union[str, os.PathLike]) -> Tuple[RasterioDataSource, DecisionConfig]:
    with open(path, "r", encoding="utf-8") as file:
        raw = json.load(file)
    dem_specs = [
        DemRasterSpec(
            path=item["path"],
            bbox_wgs84=tuple(float(x) for x in item["bbox_wgs84"]),
            name=item.get("name", "DEM"),
        )
        for item in raw["dem_rasters"]
    ]
    decision_raw = raw.get("decision", {})
    tuple_keys = {"target_soil_codes", "soil_nodata_values"}
    for key in tuple_keys:
        if key in decision_raw:
            decision_raw[key] = tuple(decision_raw[key])
    return RasterioDataSource(dem_specs, raw["soil_raster_path"], raw.get("soil_source_id")), DecisionConfig(**decision_raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="运行八组合成数据")
    parser.add_argument("--config", help="真实栅格 JSON 配置文件")
    parser.add_argument("--image", help="无人机 RGB 图像路径")
    parser.add_argument("--lon", type=float, help="WGS84 经度")
    parser.add_argument("--lat", type=float, help="WGS84 纬度")
    parser.add_argument("--output", help="可选：结果 JSON 输出路径")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo or not any((args.config, args.image, args.lon, args.lat)):
        return run_demo()
    missing = [name for name in ("config", "image", "lon", "lat") if getattr(args, name) is None]
    if missing:
        raise SystemExit("真实数据模式缺少参数：" + ", ".join("--" + name for name in missing))

    source, decision_config = load_production_config(args.config)
    result = CascadeDecisionEngine(source, decision_config).decide(args.lon, args.lat, args.image)
    output = result.to_json()
    print(output)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    return 0 if result.is_target_area else 2


if __name__ == "__main__":
    raise SystemExit(main())
